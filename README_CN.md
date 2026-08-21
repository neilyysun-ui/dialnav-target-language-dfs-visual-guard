# SE team 最终候选提交包

最终榜单名称是 `SE team`，最终方法是
`Target-Language DFS with Visual Ambiguity Guard`。方法名不带内部版本号；
代码中保留的 `v32` 只是冻结实现标识。这不是 V33，也不是早期 QFP-DFS。

主办方要求的四项材料已经分别整理为：

- 一页 A4 技术报告：`TECHNICAL_REPORT_ONE_PAGE.pdf`
- 可复现代码和说明：`source_snapshot/`、`REPRODUCIBILITY.md`
- 实际推理权重：`weights/`、`WEIGHTS_MANIFEST.json`
- 规则确认：`RULES_CONFIRMATION.md`

官网最终提交原文件为 `submission.json`，SHA256 是
`56e2596e5fc17f02439352e9ef76e4e0694c64715be67e67ae6caa929e47c652`。
公开 Test 的 SR 是 96.8421%（276/285），这不是主办方隐藏的最终 Test
Score，报告没有把两者混写。

给 GitHub 只发布代码归档，不发布 `weights/`。五个权重总计约 8.23 GB，
单独上传网盘并私发主办方；本方法自身没有训练新权重，
这里交付的是运行时实际加载的四个官方 RAINbow 权重和 CLIP ViT-B/16。

单独的 organizer 包含 `FINAL_SUBMISSION_CHECKLIST.md`、
`TEAM_INFORMATION_TO_FILL.md` 和 `EMAIL_REPLY.md`。发邮件前补全队员信息、
代码仓库和权重网盘的真实链接。不要改方法、不要重跑 Test、不要用 V33
文件替换本目录内容。
