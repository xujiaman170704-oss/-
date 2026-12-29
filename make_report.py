from __future__ import annotations
import json,statistics
from pathlib import Path

def fmt(a): return f'{statistics.mean(a):.4f} +/- {statistics.stdev(a):.4f}' if len(a)>1 else f'{a[0]:.4f} +/- 0.0000'
def main():
 root=Path('.'); s=json.loads((root/'results/summary.json').read_text()); rows=json.loads((root/'results/metrics.json').read_text()); d=json.loads((root/'results/drift_summary.json').read_text()); lines=['# REPORT_EVIDENCE','','## Refactor scope','','The frozen PyTorch router and benchmark fault model were preserved. Feedback rates are normalized. Heuristic routing feedback is bucket and tool specific. Meta uses bidirectional masked actions, validation parent re-evaluation at regime changes, and exponential forgetting. Each split contains 200 tasks.','', '## Main experiment summary','', '| Method | Train utility | Train success | Val utility | Val success | Test ID utility | Test ID success | Test OOD utility | Test OOD success | Best-so-far AUC | Online AUC |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for m,v in s.items():lines.append(f"| {m} | {v['train']['utility']:.4f} | {v['train']['success_rate']:.3f} | {v['val']['utility']:.4f} | {v['val']['success_rate']:.3f} | {v['test_id']['utility']:.4f} | {v['test_id']['success_rate']:.3f} | {v['test_ood']['utility']:.4f} | {v['test_ood']['success_rate']:.3f} | {v['best_so_far_auc_mean']:.4f} +/- {v['best_so_far_auc_sd']:.4f} | {v['online_auc_mean']:.4f} +/- {v['online_auc_sd']:.4f} |")
 lines += ['', '## AUC definitions','','Best-so-far AUC integrates the historical-best validation utility at each step. Online AUC integrates the currently evaluated candidate utility at each step.','', '## Per-seed dispersion and average steps','', '| Method | ID utility | OOD utility | ID avg steps | OOD avg steps |','|---|---:|---:|---:|---:|']
 for m in s:
  rr=[x for x in rows if x['method']==m]; lines.append(f"| {m} | {fmt([x['test_id']['utility'] for x in rr])} | {fmt([x['test_ood']['utility'] for x in rr])} | {fmt([x['test_id']['avg_steps'] for x in rr])} | {fmt([x['test_ood']['avg_steps'] for x in rr])} |")
 lines += ['', '## Budget slices (best-so-far validation utility)','', '| Method | Step 20 | Step 60 | Step 120 | Step 160 |','|---|---:|---:|---:|---:|']
 for m,v in s.items():lines.append(f"| {m} | {v['budget_slices']['20']:.4f} | {v['budget_slices']['60']:.4f} | {v['budget_slices']['120']:.4f} | {v['budget_slices']['160']:.4f} |")
 lines += ['', '## Drift experiment','', '| Method | Stage 2 minimum val utility | Stage 2 final val utility | Final shifted OOD utility | OOD success |','|---|---:|---:|---:|---:|']
 for m in ('RSI_Heuristic','RSI_Meta'):
  xs=[x for x in d if x['method']==m]; lines.append(f"| {m} | {fmt([x['stage2_min_val_utility'] for x in xs])} | {fmt([x['stage2_recovery_final_val_utility'] for x in xs])} | {fmt([x['final_test_ood']['utility'] for x in xs])} | {fmt([x['final_test_ood']['success_rate'] for x in xs])} |")
 lines += ['', '## Meta diagnostics','', 'The mechanism gate reports active Meta contexts and no-op rate in `results/sanity_check.json`. Q histories are stored in `results/q_history_meta_*.jsonl`.','', '## Limitations','', 'The strict Heuristic gate now rejects tied candidates and records rejected actions, which prevents deterministic route-edit repetition. OOD remains lower under shifted faults.']
 (root/'REPORT_EVIDENCE.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':main()
