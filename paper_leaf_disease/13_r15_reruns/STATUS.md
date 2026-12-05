# Paper 1 - R15 reruns: status

Updated **2026-11-19 04:37**  -  started Sun 15 Nov 23:48  -  elapsed 3.2 days

**Progress: 350 / 446 jobs (78%)**  `[###################......]`

Estimated time left: **68 min** (finish around Thu 19 Nov 05:45; estimates x0.71 from measured jobs)

## Stages

| Stage | What | Jobs done | State |
|---|---|---|---|
| A | Review pictures (#12, #16) | 2 / 2 | done |
| B | Recompute from saved predictions (#1,#2,#5,#14,#22) | 1 / 1 | done |
| C | L3b class-balanced head (#1,#2) | 90 / 90 | done |
| D | Embedding duplicate check (#7) | 2 / 2 | done |
| E | Timing, parameters, MACs (#8,#20) | 1 / 1 | done |
| F | Frozen 2x2x2 factorial (#6) | 128 / 128 | done |
| G | PP 2020 seeds 42/1337 for L4, L5 (#3,#18) | 21 / 21 | done |
| H | Frozen DINOv2 + LogReg (new candidate) | 0 / 96 | waiting |
| I | Fine-tuning candidates: LP-FT, draft L5', LLRD (#4,#17 + new) | 105 / 105 | done |

Answers so far: see **ANSWERS.md** in this folder. Pictures to check: **review\**.

## Problems (the run continues; failed jobs are retried once at the end)

- 2026-11-19 04:36  DINOv2 + LogReg pp2020 s17 f0: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:36  DINOv2 + LogReg pp2020 s17 f1: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:36  DINOv2 + LogReg pp2020 s17 f2: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:36  DINOv2 + LogReg pp2020 s17 f3: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:36  DINOv2 + LogReg pp2020 s17 f4: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:36  DINOv2 + LogReg pp2020 s42 f0: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:36  DINOv2 + LogReg pp2020 s42 f1: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:36  DINOv2 + LogReg pp2020 s42 f2: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:37  DINOv2 + LogReg pp2020 s42 f3: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:37  DINOv2 + LogReg pp2020 s42 f4: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:37  DINOv2 + LogReg pp2020 s1337 f0: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:37  DINOv2 + LogReg pp2020 s1337 f1: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:37  DINOv2 + LogReg pp2020 s1337 f2: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:37  DINOv2 + LogReg pp2020 s1337 f3: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
- 2026-11-19 04:37  DINOv2 + LogReg pp2020 s1337 f4: FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Users\\AUC\\Documents\\Kamal\\codeAgri\\outputs_r15\\feat\\pp2020__DINOv2_224.npy'
