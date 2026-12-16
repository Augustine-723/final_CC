# Phase Final | 雲端計算期末專案

## 同步狀態
GitHub 目前僅同步本次可傳輸的文字檔案；完整 Phase_Final.zip 仍需匯入，以下路徑及指令適用完整包，不表示模型、簡報或原始證據已上傳。

## 現在可提交的版本
`course_submission/submission/` 是正式模型與 Agent，`test_model.py` 保持原樣。不要將 research_candidates 或 r2d2_training 的候選模型覆蓋到 submission。教師的實際繳交規定優先於此包。

## 已完成的證據
- 正式30局：21無碰撞，9碰撞；平均 reward 35.748。額外診斷連續5次成功轉彎（1017–1021）。
- 全左轉：Baseline 153/300、10/10組通過；E45 145/300、10/10；E49 159/300、10/10。均屬開發診斷，不是獨立最終測試。
- 多程序 R2D2：4 Actors、16 learner updates、114非空 burn-in 樣本、119 priority changes、2 target syncs、4 policy versions。同步式單機 R2D2-style，非原論文完全非同步架構。
- Smoke 候選30局10/30成功，對照20/30；不得自動升級。歷史 Round3 模型及紀錄保留，但未有足夠雜湊證據完整證明歷史訓練鏈。
- 課程 Agent 與 R2D2 訓練 Agent 的 SHA256 不同，故分開執行並保留各自配對對照。

## Ubuntu 最終驗收（需要原本 final_cc 環境）
```bash
conda activate final_cc
cd ~/cloud_computing/Phase_Final
python verify_package.py
bash run_final.sh
```
四個模型/Agent 組合各330局，共1320局；沿用既有300左轉開發種子及官方30局，目的為重現與比較，不宣稱新獨立測試。逐局輸出與 CSV 保存；失敗時保留 final_local_* 目錄。決策只報告通過門檻，不自動覆蓋正式模型。完成後上傳 Downloads/Phase_Final_local_results_*.zip。

## 正式測試與展示影片
```bash
cd ~/cloud_computing/Phase_Final/course_submission
python -u test_model.py | tee final_official.log
python -u course_turn_check.py
python -u demo_record.py
```
影片需本機 ffmpeg（Ubuntu: sudo apt install ffmpeg）。輸出 demo_output/course_demo.mp4 及逐局結果。示範使用既有成功種子，必須標示為展示，而非盲測；正式30局完整紀錄另外提交。若重跑失敗，保留紀錄，不剪掉失敗局冒充盲測。此包內沒有已錄製的影片。

## 證據與報告
`evidence/` 是原始課程與全左轉紀錄；`r2d2_training/evidence/` 是歷史及 smoke 原始證據。`Final_Presentation.pptx`、`Presentation_Script.md`、`Final_Report.md` 可供報告使用。未取得老師原始評分文件，不保證100分；尚未完成新候選效能門檻或正式上傳。
