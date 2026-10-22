"""Read durable measurement progress without touching GPU or trial data."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
from baseline.incremental_dedup.common import write_json


def update(root):
    root = Path(root)
    lock = json.loads((root/'LOCK.json').read_text())
    queue = json.loads((root/'QUEUE_measure.json').read_text())
    expected = complete = trials = measured = 0
    jobs = []
    for dataset in ['LAION','T2I','SIFT']:
        data = json.loads((root/dataset/'data/DATA.json').read_text())
        batches = sum(x['status']=='ready' for x in data['batches'])
        for method in ['ours','nemo']:
            count = batches*len(lock['top_c' if method=='ours' else 'n_clusters'])
            expected += count
            path = root/dataset/method/'RESULTS.json'
            if not path.exists():
                jobs.append(dict(dataset=dataset,method=method,status='pending',complete=0,expected=count))
                continue
            record = json.loads(path.read_text())
            done = sum(x['status']=='complete' for x in record['configs'])
            complete += done
            trials += sum(len(x['trials']) for x in record['configs'])
            measured += sum(sum(not t['warmup'] for t in x['trials']) for x in record['configs'])
            jobs.append(dict(dataset=dataset,method=method,status=record['status'],complete=done,expected=count))
    value = dict(updated_utc=datetime.now(timezone.utc).isoformat(),queue_status=queue['status'],
                 current=queue['current'],complete_configurations=complete,expected_configurations=expected,
                 completed_trials_including_warmup=trials,completed_measured_trials=measured,
                 expected_measured_trials=expected*lock['repeats'],jobs=jobs)
    write_json(root/'PROGRESS.json',value)
    lines=['# 正式评测进度','',f"更新（UTC）：{value['updated_utc']}",
           f"状态：{value['queue_status']}；当前任务：{value['current']}",
           f"完整配置：{complete}/{expected}；正式测量次数：{measured}/{expected*lock['repeats']}（另有预热）。",'',
           '|数据|方法|状态|完整配置|','|---|---|---|---:|']
    for row in jobs:
        lines.append(f"|{row['dataset']}|{row['method']}|{row['status']}|{row['complete']}/{row['expected']}|")
    lines += ['', '部分进度不能当作最终比较结论。最终汇总为REPORT.md、TIME_RECALL.png及QPS_RECALL.png。','']
    (root/'PROGRESS.md').write_text('\n'.join(lines))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',type=Path,required=True)
    print(json.dumps(update(p.parse_args().run),ensure_ascii=False))
