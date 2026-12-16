# Vision-Based Autonomous Driving at Intersections Using DRQN and R2D2

## 研究目的
在 Highway-env intersection-v0 使用單一 Agent、連續四張64×64灰階影像與三個離散速度動作，完成無碰撞路口通行。課程任務為連續三次成功轉彎；95%單局左轉是額外研究目標，未達成。

## 方法
CNN 提取視覺特徵，LSTM 維持循環記憶，Dueling head 估計 Q-values。歷史混合模型包含 VisualBrake 等視覺決策元件。R2D2-style 使用四個獨立 CPU Actor、中央 Learner、prioritized sequence replay、burn-in 10、unroll 12、5-step Double DQN、value rescaling、target/actor 同步。單機同步波次與原始非同步方法不同。環境狀態僅供訓練獎勵及評估，不作為 Agent 輸入。

## 實驗結果
| 測試 | 結果 |
|---|---|
| 正式固定30局（1000–1029） | 21無碰撞、9碰撞、reward 35.748 |
| 正式環境額外診斷 | 連續5次成功轉彎、1017–1021 |
| 全左轉 Baseline | 153/300，10/10組通過 |
| 全左轉 E45 | 145/300，10/10組通過 |
| 全左轉 E49 | 159/300，10/10組通過 |
| R2D2 smoke | 4 Actors、16 updates、114 burn-in、119 priority changes、2 target syncs |
| Smoke 配對驗證 | Baseline 20/30 vs Candidate 10/30；streak 6 vs 5 |

全左轉種子按自然生成路線選取，於策略執行前固定。單局成功率與30局內至少連續成功三次為不同指標。10組皆通過不能保證未來100%通過。煙霧測試僅證明架構運行；新候選效能明顯退步，不替換正式模型。

## 版本及來源限制
正式 Agent SHA256: 691eeea8f502138d9e5ecc116aafae3ef399c24909408a6a48241bc1047844a9。R2D2 smoke Agent SHA256: 3dc5e4181d123ccf8ecca8bd9c1f4c20da5fbe0f08fd26e22e977a2a6cc94341。共同正式權重 SHA256: 5f78f930283df28affc3fa0c26d6b8b597de7ee9e129c3ce1aad630cd56a6051。新候選雜湊可對應 smoke proof；歷史候選與訓練紀錄的完整來源鏈不足。兩版本獨立保留，尚需本機最終配對驗收。GPU 未啟用。教師評分未核定。

## 結論
保留已驗收的正式模型，提交獨立 R2D2 原始碼及實際執行證據；不把 smoke pass 當成新模型效能通過。最終模型來源及教師是否接受同步式實作仍需確認。

## 原始資料索引（完整 Phase_Final 本機包內路徑；本次文件提交不代表這些檔案已同步）
- evidence/course_final_test.log；evidence/course_turn/course_turn_results.csv
- evidence/all_left/runs/e52_left/{manifest.json,episodes.csv,results.json,seeds.json}
- r2d2_training/evidence/smoke/runs/r2d2_smoke/{manifest.json,proof.json,actors.csv,learner.csv,baseline/episodes.csv,candidate/episodes.csv}
- r2d2_training/evidence/round{2,3,4}/{config.json,update_counts.json,training.csv}
