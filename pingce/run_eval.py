# 检索评测：读取评测集，复用 query_chunks 的真实检索链路，统计命中指标并输出明细
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# 允许直接从项目根目录执行 pingce/run_eval.py
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from zhishiku.config import SUPPORTED_EXTENSIONS, ensure_dirs
from zhishiku.vectors import query_chunks

CORPUS_DIR = BASE_DIR / 'pingce' / 'corpus'
DEFAULT_CASES_PATH = BASE_DIR / 'pingce' / 'eval_cases.json'
OUTPUT_DIR = BASE_DIR / '2026-11-10' / 'qwen-agent-kb' / 'outputs'
RECALL_KS = (1, 3, 5)


def load_cases(path: Path) -> list[dict]:
    """读取评测集，逐条补齐 id 并校验必填字段。"""
    payload = json.loads(path.read_text(encoding='utf-8'))
    cases = payload.get('cases') or []
    if not cases:
        raise ValueError(f'评测集为空：{path}')
    for index, case in enumerate(cases, start=1):
        case.setdefault('id', f'q{index:02d}')
        if not str(case.get('question', '')).strip():
            raise ValueError(f'第 {index} 条缺少 question')
        if 'expected_files' not in case:
            raise ValueError(f'{case["id"]} 缺少 expected_files（无答案题请填空数组）')
    return cases


def ingest_corpus() -> None:
    """把 pingce/corpus 下的自造语料入库，按内容哈希自动跳过已存在的文件。"""
    from zhishiku.ingest import ingest_file

    ensure_dirs()
    for path in sorted(CORPUS_DIR.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        result = ingest_file(path.name, path.read_bytes())
        if result['skipped']:
            print(f'[语料] {path.name} 已存在，跳过')
        else:
            print(f'[语料] {path.name} 入库完成，{result["chunk_count"]} 块')


def chunk_rank(results: list[dict], expected_files: list[str], keywords: list[str]) -> int | None:
    """返回关键词全部被覆盖时的最小排名；关键词可以分布在多个片段中。"""
    if not keywords:
        return None
    remaining = set(keywords)
    for rank, item in enumerate(results, start=1):
        if item['filename'] not in expected_files:
            continue
        for keyword in list(remaining):
            if keyword in item['text']:
                remaining.discard(keyword)
        if not remaining:
            return rank
    return None


def evaluate_case(case: dict, top_k: int) -> dict:
    """对单条问题走真实检索链路，记录命中排名与 top-k 结果。"""
    expected_files = list(case.get('expected_files') or [])
    expected_pages = list(case.get('expected_pages') or [])
    expected_keywords = list(case.get('expected_keywords') or [])
    results = query_chunks(case['question'], top_k)

    file_ranks = [
        rank for rank, item in enumerate(results, start=1)
        if item['filename'] in expected_files
    ]
    page_ranks = [
        rank for rank, item in enumerate(results, start=1)
        if item['filename'] in expected_files and item['page_num'] in expected_pages
    ]
    first_file_hit = next(
        (item for item in results if item['filename'] in expected_files), None
    )
    first_chunk_rank = chunk_rank(results, expected_files, expected_keywords)

    return {
        'id': case['id'],
        'question': case['question'],
        'type': '有答案' if expected_files else '无答案',
        'expected_files': expected_files,
        'expected_pages': expected_pages,
        'expected_keywords': expected_keywords,
        'note': case.get('note', ''),
        'file_hit': {str(k): any(rank <= k for rank in file_ranks) for k in RECALL_KS},
        'page_hit': (
            {str(k): any(rank <= k for rank in page_ranks) for k in RECALL_KS}
            if expected_pages else {}
        ),
        'chunk_hit': (
            {str(k): first_chunk_rank is not None and first_chunk_rank <= k for k in RECALL_KS}
            if expected_keywords else {}
        ),
        'first_file_rank': file_ranks[0] if file_ranks else None,
        'first_page_rank': page_ranks[0] if page_ranks else None,
        'first_chunk_rank': first_chunk_rank,
        'file_hit_in_top_k': any(rank <= top_k for rank in file_ranks),
        'chunk_hit_in_top_k': first_chunk_rank is not None and first_chunk_rank <= top_k,
        'hit_file': first_file_hit['filename'] if first_file_hit else '',
        'hit_page': first_file_hit['page_num'] if first_file_hit else None,
        'top1': results[0] if results else None,
        'results': [
            {
                'rank': rank,
                'filename': item['filename'],
                'page_num': item['page_num'],
                'chunk_index': item['chunk_index'],
                'score': item['score'],
                'text': item['text'],
            }
            for rank, item in enumerate(results, start=1)
        ],
    }


def summarize(rows: list[dict], top_k: int) -> dict:
    """按文件级、页级与片段级统计 Recall@k、MRR 和总体命中率。"""
    answerable = [row for row in rows if row['type'] == '有答案']
    page_cases = [row for row in answerable if row['expected_pages']]
    chunk_cases = [row for row in answerable if row['expected_keywords']]

    def rate(values: list[bool]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    def mrr(ranks: list[int | None]) -> float:
        return round(sum(1 / rank if rank else 0 for rank in ranks) / len(ranks), 4) if ranks else 0.0

    file_recall = {str(k): rate([row['file_hit'][str(k)] for row in answerable]) for k in RECALL_KS}
    page_recall = {str(k): rate([row['page_hit'][str(k)] for row in page_cases]) for k in RECALL_KS}
    chunk_recall = {str(k): rate([row['chunk_hit'][str(k)] for row in chunk_cases]) for k in RECALL_KS}
    overall_hits = sum(1 for row in answerable if row['file_hit_in_top_k'])
    return {
        'top_k': top_k,
        'answerable_count': len(answerable),
        'page_case_count': len(page_cases),
        'chunk_case_count': len(chunk_cases),
        'no_answer_count': len(rows) - len(answerable),
        'file_recall': file_recall,
        'page_recall': page_recall,
        'chunk_recall': chunk_recall,
        'file_mrr': mrr([row['first_file_rank'] for row in answerable]),
        'page_mrr': mrr([row['first_page_rank'] for row in page_cases]),
        'chunk_mrr': mrr([row['first_chunk_rank'] for row in chunk_cases]),
        'overall_hits': overall_hits,
        'overall_hit_rate': rate([row['file_hit_in_top_k'] for row in answerable]),
    }


def format_expected(row: dict) -> str:
    """把期望目标格式化成终端可读文本。"""
    if not row['expected_files']:
        return '无答案'
    files = '、'.join(row['expected_files'])
    if row['expected_pages']:
        pages = '、'.join(f'p{page}' for page in row['expected_pages'])
        return f'{files}（{pages}）'
    return files


def format_result(item: dict | None) -> str:
    """格式化单条检索结果。"""
    if not item:
        return '无结果'
    return f'{item["filename"]} p{item["page_num"]} c{item["chunk_index"]} {item["score"]:.4f}'


def print_report(rows: list[dict], metrics: dict) -> None:
    """打印汇总表与逐条明细。"""
    print()
    print('================ 检索评测汇总 ================')
    print(f'有答案题：{metrics["answerable_count"]} 条；'
          f'页级标注：{metrics["page_case_count"]} 条；'
          f'片段标注：{metrics["chunk_case_count"]} 条；'
          f'无答案题：{metrics["no_answer_count"]} 条；'
          f'top-k：{metrics["top_k"]}')
    print(f'{"指标":<16}{"Recall@1":>10}{"Recall@3":>10}{"Recall@5":>10}')
    file_recall = metrics['file_recall']
    page_recall = metrics['page_recall']
    chunk_recall = metrics['chunk_recall']
    print(f'{"文件级命中":<16}{file_recall["1"]:>10.4f}'
          f'{file_recall["3"]:>10.4f}{file_recall["5"]:>10.4f}')
    print(f'{"页级命中":<16}{page_recall["1"]:>10.4f}'
          f'{page_recall["3"]:>10.4f}{page_recall["5"]:>10.4f}')
    print(f'{"片段级命中":<16}{chunk_recall["1"]:>10.4f}'
          f'{chunk_recall["3"]:>10.4f}{chunk_recall["5"]:>10.4f}')
    print(f'MRR（文件级）：{metrics["file_mrr"]:.4f}')
    print(f'MRR（页级）：{metrics["page_mrr"]:.4f}')
    print(f'MRR（片段级）：{metrics["chunk_mrr"]:.4f}')
    print(f'总体命中率（有答案题，top-{metrics["top_k"]} 文件命中）：'
          f'{metrics["overall_hits"]}/{metrics["answerable_count"]} = '
          f'{metrics["overall_hit_rate"]:.4f}')
    print()

    print('---------------- 逐条明细 ----------------')
    for row in rows:
        if not row['expected_files']:
            head = '无答案题'
        elif row['file_hit_in_top_k']:
            head = f'命中@文件第 {row["first_file_rank"]} 位'
        else:
            head = '未命中'
        if row['expected_pages']:
            page_state = (f'页命中@第 {row["first_page_rank"]} 位'
                          if row['first_page_rank'] else '页未命中')
            head = f'{head} / {page_state}'
        if row['expected_keywords']:
            chunk_state = (f'片段命中@第 {row["first_chunk_rank"]} 位'
                           if row['first_chunk_rank'] else '片段未命中')
            head = f'{head} / {chunk_state}'

        hit = f'{row["hit_file"]} p{row["hit_page"]}' if row['hit_file'] else '无'
        print(f'[{row["id"]}] {head} | 期望 {format_expected(row)} | 命中 {hit} '
              f'| top1 {format_result(row["top1"])}')
        print(f'      {row["question"]}')
        # 文件、页、片段任一层未命中都打印前三条，方便直接看坏例子
        if not row['file_hit_in_top_k'] or (row['page_hit'] and not row['page_hit']['5']) \
                or (row['chunk_hit'] and not row['chunk_hit']['5']):
            top3 = ' | '.join(format_result(item) for item in row['results'][:3])
            print(f'      top3：{top3}')
    print()


def write_outputs(rows: list[dict], metrics: dict, label: str) -> tuple[Path, Path]:
    """把汇总与明细写入 outputs，JSON 保留全文，CSV 便于对比分数。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    json_path = OUTPUT_DIR / f'eval_{label}_{stamp}.json'
    csv_path = OUTPUT_DIR / f'eval_{label}_{stamp}.csv'

    payload = {
        'label': label,
        'created_at': datetime.now().isoformat(timespec='seconds'),
        'metrics': metrics,
        'cases': rows,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    fields = [
        'id', 'type', 'question', 'expected_files', 'expected_pages', 'expected_keywords',
        'file_hit_top1', 'file_hit_top3', 'file_hit_top5', 'first_file_rank',
        'page_hit_top1', 'page_hit_top3', 'page_hit_top5', 'first_page_rank',
        'chunk_hit_top1', 'chunk_hit_top3', 'chunk_hit_top5', 'first_chunk_rank',
        'top1_file', 'top1_page', 'top1_score', 'top3',
    ]
    with csv_path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            top1 = row['top1']
            writer.writerow({
                'id': row['id'],
                'type': row['type'],
                'question': row['question'],
                'expected_files': '|'.join(row['expected_files']),
                'expected_pages': '|'.join(str(page) for page in row['expected_pages']),
                'expected_keywords': '|'.join(row['expected_keywords']),
                'file_hit_top1': int(row['file_hit']['1']),
                'file_hit_top3': int(row['file_hit']['3']),
                'file_hit_top5': int(row['file_hit']['5']),
                'first_file_rank': row['first_file_rank'] or '',
                'page_hit_top1': int(row['page_hit']['1']) if row['page_hit'] else '',
                'page_hit_top3': int(row['page_hit']['3']) if row['page_hit'] else '',
                'page_hit_top5': int(row['page_hit']['5']) if row['page_hit'] else '',
                'first_page_rank': row['first_page_rank'] or '',
                'chunk_hit_top1': int(row['chunk_hit']['1']) if row['chunk_hit'] else '',
                'chunk_hit_top3': int(row['chunk_hit']['3']) if row['chunk_hit'] else '',
                'chunk_hit_top5': int(row['chunk_hit']['5']) if row['chunk_hit'] else '',
                'first_chunk_rank': row['first_chunk_rank'] or '',
                'top1_file': top1['filename'] if top1 else '',
                'top1_page': top1['page_num'] if top1 else '',
                'top1_score': top1['score'] if top1 else '',
                'top3': ' | '.join(
                    f'{item["filename"]} p{item["page_num"]} {item["score"]:.4f}'
                    for item in row['results'][:3]
                ),
            })
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description='检索评测：复用 query_chunks，统计文件级/页级命中与 MRR')
    parser.add_argument('--cases', default=str(DEFAULT_CASES_PATH), help='评测集 JSON 路径')
    parser.add_argument('--top-k', type=int, default=5, help='每次检索返回的条数，至少 5')
    parser.add_argument('--label', default='run', help='结果文件名标签，用于区分不同版本')
    parser.add_argument('--ingest-corpus', action='store_true', help='运行前先把 pingce/corpus 下的语料入库')
    args = parser.parse_args()

    if args.top_k < 5:
        parser.error('--top-k 至少为 5，否则无法计算 Recall@5')

    if args.ingest_corpus:
        ingest_corpus()

    cases = load_cases(Path(args.cases))
    rows = [evaluate_case(case, args.top_k) for case in cases]
    metrics = summarize(rows, args.top_k)
    print_report(rows, metrics)
    json_path, csv_path = write_outputs(rows, metrics, args.label)
    print(f'结果已写入：{json_path.relative_to(BASE_DIR)}')
    print(f'结果已写入：{csv_path.relative_to(BASE_DIR)}')


if __name__ == '__main__':
    main()
