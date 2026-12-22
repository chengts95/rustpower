# Milestone 5 验收报告

2026-12-22 · RustPower · Windows x64

`KronCpfKernel::run_nonsmooth` 和 `AugmentedStudy::run_cpf` 默认使用 `FastBounce`。
逐个切换点及光滑鼻点的精确认证使用 `run_nonsmooth_with_mode(&opts, EventMode::ExactEvents)`。
两个模式都只在 `track_spectral = true` 时计算谱。普通快速步保留独立单位增益 KKT、约束状态码和递归弧长，跳过稀疏事件装配与事件表深拷贝。
自由步失败或切换约束的同时加载方向反转时，回滚并精确定位，出射点须通过自由校正与 KKT 审计。

## Release 实测

各列按 **FastBounce / ExactEvents** 排列。加速比按两种模式的总耗时计算。

| 后端 | 场景 | 总耗时 ms | 接受步数 | ms/step | 稀疏分解次数 | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| KLU | IEEE 118 无约束 | 6.815 / 7.816 | 40 / 40 | 0.1704 / 0.1954 | 122 / 138 | 1.15× |
| KLU | IEEE 118 QLim | 32.604 / 107.260 | 74 / 93 | 0.4406 / 1.1533 | 246 / 581 | 3.29× |
| KLU | IEEE 118 NativeGlobal | 7.406 / 55.705 | 17 / 42 | 0.4357 / 1.3263 | 77 / 311 | 7.52× |
| KLU | IEEE 300 QLim | 88.389 / 152.172 | 24 / 46 | 3.6829 / 3.3081 | 319 / 500 | 1.72× |
| Faer | IEEE 118 无约束 | 20.929 / 23.559 | 40 / 40 | 0.5232 / 0.5890 | 122 / 138 | 1.13× |
| Faer | IEEE 118 QLim | 65.878 / 175.140 | 74 / 93 | 0.8902 / 1.8832 | 246 / 581 | 2.66× |
| Faer | IEEE 118 NativeGlobal | 24.676 / 116.338 | 17 / 42 | 1.4516 / 2.7700 | 77 / 311 | 4.71× |
| Faer | IEEE 300 QLim | 241.183 / 392.229 | 24 / 46 | 10.0493 / 8.5267 | 319 / 500 | 1.63× |

同一工作区串行运行，各预热 1 次后取 5 次总耗时的中位数。使用 `CpfStats`，包含基点、重试和定位，排除读盘与建模。步数为接受点数减一。
两种模式均关闭谱追踪，传入容差 1e-6，精确认证收紧至 1e-10。初始步长 0.15，最小步长 1e-6。
表中四个场景依次追加 2、40、2、10 个下支点。长下支用例的步长上限为 0.15，其余为 0.4。
相同的追加点数可能覆盖不同的弧长。IEEE 300 的每步分解次数为 13.29 / 10.87，两后端的高速模式单步成本均较高，总耗时仍下降。

## 数值验收

- IEEE 118 无约束和 IEEE 300 QLim 的 SNB 定位分别为 0 / 3 轮和 0 / 5 轮。Hermite 估计与精确 λ 分别为 3.1875593202 / 3.1875588920、0.9814771458 / 0.9813928181。高速 SNB 事件的残差和可选谱来自已校正的下支端点。
- IEEE 118 QLim 与 NativeGlobal 都在 9 号母线定位到 λ≈2.0781431660、μ≈−5.401004。QLim 首个弹回点后又接受了 40 点。RVC 限幅与释放、D=2 和 3 的递归及扁平 LIB、VSC 电流圆、储能视在功率圆均通过。分布式平衡在 λ=1.2 返回有功耗尽。
- 专项用例检查每个下支点的自由校正与独立单位增益 KKT，固定拓扑符号构建一次。关闭追踪时各项谱为 None，IEEE 对照用例中稠密 SVD 计数增量为零。
- Faer、KLU 各通过 cpf 2 项、v2_core 21 项、gfem_subdomains 15 项、kron_ecs 50 项，共 88 项。最终库测试使用带调试断言的 test 配置（优化级别 1）及 release 各复核一次。两项原有大型忽略用例未跑，计时测试单独执行。改动文件的 rustfmt 检查和 git diff --check 均通过。

## 复测

```powershell
cargo test --release --features klu --lib benchmark_modes -- --ignored --nocapture --test-threads=1
cargo test --release --lib benchmark_modes -- --ignored --nocapture --test-threads=1
```
