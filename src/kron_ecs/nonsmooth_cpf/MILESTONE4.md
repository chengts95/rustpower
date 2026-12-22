# Milestone 4 验收报告

2026-12-22，RustPower 0.6.1。测试使用默认 Faer 和启用 `--features klu` 的 KLU。
事件位置取自 `EventRecord.lambda`。首个下支点按 `accepted_index` 读取，电压误差取各母线复电压差的最大模。

## NativeGlobal 与 Schur

| 指标 | Faer | KLU | 验收上限 |
| --- | ---: | ---: | ---: |
| 尖锐 LIB 的加载参数绝对差 | 4.44e-16 | 4.44e-16 | 1e-10 |
| 尖锐 LIB 的方向比 μ 绝对差 | 3.55e-15 | 4.44e-15 | 1e-9 |
| 首个下支点电压误差 | 1.24e-16 | 1.11e-16 | 1e-9 |
| NativeGlobal 首个下支点单位增益 KKT | 6.83e-14 | 6.77e-14 | 1e-9 |
| 双 PV 同时切换的矩阵差无穷范数 | 8.88e-16 | 1.55e-15 | 1e-10 |
| IEEE 118 首个下支点单位增益 KKT | 6.39e-14 | 5.53e-14 | 1e-10 |

IEEE 118 在 9 号母线触发 QLim LIB。Faer 得到 λ = 2.078143166027511、μ = −5.401003656615472，KLU 得到 λ = 2.078143166027508、μ = −5.401003656615423。
分布式平衡机组在 λ = 0.5 首次切换，两个后端均在 λ = 1.2000000000000002 返回 `ActivePowerExhausted`。邻近无功限制未触发 LIB。

专项用例还覆盖了 CoordinatedRvc、StarPlant 成员与总限、扁平化联络线控制。NativeGlobal 每次 SolverPre 结束时检查边框表和自定义槽均为空。固定拓扑仅构建一次符号分解，光滑步不添加事件未知量。Live 子域使用 Schur，NativeGlobal 对该输入明确报错。

## VSC 与储能

下表取两套线性求解器的最大绝对事件残差。VSC 交叉运行 Schur、NativeGlobal 与 LocalSsn、NewtonSchur 的四种组合。储能按两种网络后端对照。

| 事件 | 最大绝对残差 |
| --- | ---: |
| VSC 电流圆，含 PCC 与双圆同点 | 2.33e-13 |
| VSC 调制圆，含释放与双圆同点 | 9.06e-14 |
| VSC DC 包络 | 8.33e-17 |
| VSC VoltVar 折点 | 0 |
| 储能 P / Q 盒限 | 2.78e-17 / 8.33e-17 |
| 储能 Volt-Watt / Volt-VAR 折点 | 0 / 0 |
| 储能视在功率圆 | 3.95e-15 |

VSC 电流圆单独触限时 λ ≈ 0.832925657895，μ ≈ 0.074406088702。所有 VSC 专项对照的出射单位切线最大分量差为 8.62e-15，已接受点最大 KKT 为 9.81e-14。事件 CPF 保留 PCC 无功命令坐标，以电压误差和无功通道的 KKT 驻点条件闭合方程。双圆同点时按调制圆、电流圆排序，LCP 得到 η ≈ (0, 0.151003)、w ≈ (0.048321, 0)，只有电流圆继续活动。

储能在相同的 λ ≈ 0.952453935516 触圆，ActiveFirst 与 ReactiveFirst 的 μ 分别为 0.074353264558 和 0.255059660429。两种优先级均验证了优先轴输出，SOC 保持初值。主轴在精确极点解除限幅时，局部消元失秩，返回 `DegenerateEvent`，不签发出射点。

独立二母线交流功率平衡验证沿出射切线分别前进 0.001 和 0.0005。VSC 电流圆的残差比为 3.999894，储能盒限、折点与圆边界为 3.999845 至 3.999919。其中 P = 0.269999、Smax = 0.27 的近极点残差比为 3.999896。二阶预测误差的理论比值为 4。

## 全量回归

| 命令 | Faer 通过 | 加 `--features klu` 通过 |
| --- | ---: | ---: |
| `cargo test --test cpf` | 2 | 2 |
| `cargo test --test v2_core` | 21 | 21 |
| `cargo test --test gfem_subdomains` | 15 | 15 |
| `cargo test --lib kron_ecs` | 46 | 46 |
| 合计 | 84 | 84 |

每种配置保留前 76 项，新增 8 项，失败 0 项。库测试中原有的两个 ACTIVSg70k 用例带有 `#[ignore]`，未计入通过数。
`git diff --check` 和本轮全部 Rust 文件的 `rustfmt --edition 2024 --check` 均通过。
按开工前工作区快照统计，12 个文件新增 1576 行、删除 103 行，净增 1473 行，含测试与本文档。
禁改路径未产生本轮改动。开工时 `src/cpf/kernel.rs` 已有未提交差异，复核时 SHA-256 与开工前相同。

## 复核方法

运行 `cargo test --lib backend_and_devices_tests -- --nocapture` 和 `cargo test --lib backend_and_devices_tests --features klu -- --nocapture` 可复现实测数据。专项断言见 [backend_and_devices_tests.rs](backend_and_devices_tests.rs)，消元公式见 [README.md](README.md)。
