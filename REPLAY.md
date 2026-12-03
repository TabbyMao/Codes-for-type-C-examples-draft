# 从例子到全套计算 / Replaying the half-slope calculations

以下编号是配套阅读地图的 **01–79**。每个命令框均从解压后的根目录（能看到 `II/` 和 `III/` 的目录）执行。命令使用 Bash，圆括号表示临时切换目录，运行结束自动返回。程序在工作目录内写入缓存。先读一个例子，可直接执行 `python worked_example.py`。

Start each block at the extracted project root, in Bash. The numbers refer to the reading map. A parenthesized block changes directory for that block only. Rebuild the intermediate products in the order below. The generated point samples, matrices and large pickle caches can all be regenerated.

## 准备环境 / Environment

Python 阶段使用 NumPy、SciPy、SymPy。复算使用 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0、SymPy 1.14.0。下面的命令在同一个终端运行；限制 BLAS 线程数可减少大矩阵并行运算的内存压力。奇异性部分另需安装带标准库的 **Singular**（本次为 4.4.1，命令名大小写为 `Singular`）。用 `verify_chi5.py` 直接比对 PDF 时，系统中还需有 Poppler 的 `pdftotext`。不提供 PDF 参数时，该程序自行检验 321 项及其摘要值。

The Python setup below reproduces the package versions used in this replay. Install Singular separately for sections 6–7. Its standard libraries include `primdec.lib` and `normal.lib`. Poppler is needed only for the optional PDF-input comparison.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 sympy==1.14.0
export OPENBLAS_NUM_THREADS=1
python worked_example.py
```

## 1. 顶点、完整旗与符号扭曲 / Flags and stabilizer characters · 01, 08–12

从三个顶点开始，然后看 Iwahori 例子如何把同一批旗分成三个零模式。四次秩四计算各生成一份 `data_<tag>.pkl`。`analyse_iw.py` 读取全部四份并写入 `iw_fit.pkl`；随后汇总。预期检查为每组 30 个顶点记录、29 种 Iwahori 类型、72 个 alcove。最终的 776 还用到迹模型和报告给出的 K3 项。

The rank-two counts precede the four runs needed for the rank-four fit. At rank two the nontrivial-character traces by vertex are −1, 0, −1. The associated cohomological dimensions are 1, 0, 1. Rank-four summation gives 296 + 6 × 48 + 192 = 776 under the model.

```bash
(
  set -e
  cd II
  for r in 0 1 2; do python lattice_fixed.py 2 "$r" 7 1,2 6; done
  python lattice_fast.py 2 7 vertex 1,2 1,2
  python lattice_fast.py 2 7 iwahori 1,2 1,2
  python lattice_fast.py 3 11 iwahori 1,2,4 1,2,4
  python scan_ap.py
  python lattice_fast2.py 4 11 1,2,3,4 1,2,3,4 n4p11split
  python lattice_fast2.py 4 11 1,3,4,5 1,3,4,5 n4p11sq
  python lattice_fast2.py 4 13 1,2,3,4 1,2,3,4 n4p13ns
  python lattice_fast2.py 4 13 1,2,3,5 1,2,3,5 n4p13sq
  python analyse_iw.py
  python sum_iw.py
)
```

## 2. 从 Dunkl 算子到表示论表格 / Part II algebra · 02–07, 13–20

地图的 03–05 和 17 是函数摘录。运行 `dunkl.py` 和 `trinh_test.py` 即会用到它们。20 是原报告的复算命令索引。最后的制表脚本依赖上节四份计数和拟合文件。

Entries 03–05 and 17 are functions inside the modules, and 20 is the command index. The table driver requires the four point-count files plus the fit. This copy directs generated LaTeX tables to the project’s `tables/` directory.

```bash
(
  set -e
  cd II
  for n in 2 3 4; do
    python dunkl.py "$n" 1/2 1/2
    python dunkl.py "$n" 1/2 0
  done
  python mackey.py
  python predict.py
  python calibrated.py
  python monodromy.py
  python hecke.py 4
  python trinh_test.py 4
  python trinh_endo.py
  python make_tables.py
)
```

## 3. 球形秩、有限维判据与射线 / Spherical ranks, finiteness and ray · 21–35

`sph1d.py` 的三个命令行参数分别是秩、符号类型（χ 对应 −1）、平移量 M。M=1 的参数为 c=3/2。Gram 矩阵的模素数秩和精确有限维判据由不同程序计算。断点文件按 M 单独存储。继续一段区间前必须已经保存该 M 的上一层。s10 写入 1–31 层；s11 从这份文件继续。s06 写入 `nchi_chi5.pkl`，**s08 和后面的 s07 均需它**。s09 用第二个素数 999983 独立重算 M=3 的前 24 层，不读取 s08 输出。

Start the checkpointed runs at level zero. Keep the same M when resuming. The exact finite-dimensionality criterion reads generated level data. For the ray comparisons use s06 before s08 and s07. Run s09 to check the lower half at the second prime. The final, separately attached verifier uses rational arithmetic and its own base character.

```bash
(
  set -e
  cd III
  python sph1d.py 5 -1 1
  python snippets/s01_sph1d_validation.py
  python snippets/s02_new_values.py
  python sph1d_resume.py 1 0 20
  python sph1d_resume.py 2 0 29
  python sph1d_resume.py 2 30 33
  python sph1d_resume.py 2 34 35
  python snippets/s10_fdcrit_validation.py
  python snippets/s11_fd_M34.py
  python snippets/s12_fd_sweep.py
  python ray.py 5 '' 5 0,1,2,3,4,5,6
  python snippets/s05_ray_validation.py
  python snippets/s06_ray_predictions.py
  python snippets/s08_half_characters.py
  python snippets/s09_second_prime.py
  python verify_chi5.py
)
```

`verify_chi5.py` 的可选位置参数是原报告 PDF 或其 `pdftotext -layout` 文本的实际路径。传入文件后，程序还会解析附录 A.1 并逐项比较。/ An optional path to the original report PDF or its layout-preserving text adds a direct comparison with Appendix A.1.

## 4. 从 Plücker 子式到权空间 / Plücker sections and graded comparison · 36–51

36–40 是 `quot_degrees.py` 和 `quot_sections.py` 的函数摘录，由后面的脚本调用。下面先独立生成几何侧数据，然后才将其与表示侧比较。`chi5_m3_cached.py` 把重复的 lambdify 提到循环外；原始打印版本为 `chi5_m3.py`，可用同一解释器直接运行。

附带的 chart_demo.py 在一个具体有理点计算子式，再把候选子式展开成图表参数的多项式，按单项式系数在 ℚ 上求秩。它直接核对“一项三次单项式”子式的全体张成空间。/ The supplementary chart_demo.py checks both a concrete point and the rational coefficient span of the one-cubic minors on the chart.

Stage A generates `z_bases_K680.pkl`. Stage F needs this file. The printed `python z_stage.py F` retains the product blocks in memory and exceeded the memory available in this replay. The supplied `z_stageF_stream.py` accumulates one weight at a time on the same 680 input points, using Φ₅ rather than C₅ in the streaming method of `z_stageC.py`. The two streaming programs write different outputs. Run them in sequence to limit peak memory.

```bash
(
  set -e
  cd III
  python chart_demo.py
  python snippets/s03_layer_products.py
  python det_sections.py
  python snippets/s04_product_candidates.py
  python chi5_m2.py
  python chi5_m3_cached.py
  python chi5_graded.py 180 4
  python z_test.py 240
  python z_m5.py
  python z_stage.py A
  python z_stageF_stream.py
  python z_stageC.py
  python snippets/s07_compare_m56.py
)
```

s07 的三个真实输入是 s06 的 `nchi_chi5.pkl`、`z_m5.py` 的 `z_graded_m5.pkl`、F 阶段的 `z_m6_F.pkl`。`z_m6_C.pkl` 给出坐标环的六次结果；s07 中用于求有限差分的 h_C、h_F 数列是脚本内的数据。m=5、6 的逐权比较分别应得到 76 项和 91 项，相应总和为 8932、19460。

s07 reads those three files to compare the ray and the sheaf. The coordinate-ring calculation C is an additional check. The Hilbert-function arrays used for the finite differences at the end of s07 are literals.

## 5. 饱和性、极限与切空间 / Saturation and tangent tests · 52–55

```bash
(
  set -e
  cd III
  python saturation.py 300 2
  python sat3.py
  python snippets/s13_limit_a2.py
  python tangent2.py
  python tangent3.py
)
```

`tangent3.py` 和它读取的 `saturation_seed.py` 按报告说明重建，为另一组随机种子和采样数的检验。早期路径对切空间作行数压缩，可能在第二个顶点多报生成元；最后应与步骤 78 的生成检验比较。/ The alternate-seed files were reconstructed from the report’s description. The original tangent compression can inflate the estimate at the second fixed point. Use the larger-generation check in section 7 for the corrected comparison.

## 6. 第一个局部环 / The chart at p′₂₃ · 56–70

先生成局部环的关系和理想，再运行 Singular。57 与 59 是 Singular 在指定环中读取的多项式输入。单独调用这些输入文件缺少周围脚本定义的环。/ The local search writes `normal/rel_p23_D12.pkl` and `.sing`. Verification also emits `normal/phi_p23.sing`. These two Singular inputs are read inside the driver that defines the ring. `surface_S2.py` provides `restriction_to_S.pkl` for both transform tests.

```bash
(
  set -e
  cd III
  python normal/local_ring2.py p23 12
  python normal/verify_and_phi.py
  python normal/surface_S.py
  python normal/surface_S2.py
  python normal/transform_S.py
  python normal/transform_S_phi.py
)
(
  set -e
  cd III/normal
  Singular -q p23_step1.sing
  Singular -q p23_step2.sing
  Singular -q p23_step3_prefix.sing
  Singular -q p23_step3_schreyer.sing
  Singular -q p23_step4.sing
  Singular -q p23_normal2.sing
  Singular -q p23_delta.sing
  Singular -q p23_cyclic.sing
)
```

原始 `p23_step3.sing` 的最后一步用 mres 求自由解消；报告记录此步耗尽内存，本次有界重跑也未完成。以上两份辅助文件分别运行原脚本的前段及 Schreyer 解消后极小化的算法。可在 `III/normal/` 用 `Singular -q p23_step3.sing` 重试原始命令。

The prefix and the Schreyer driver make the two parts separately reproducible. The auxiliary Schreyer calculation completed over ℚ. Results produced by modular sampling elsewhere keep their corresponding field and sampling qualifications.

## 7. 第二个固定点 / The chart at p′₂₂₁ · 71–79

`p221_setup2.py` 写出候选生成元缓存；**随后要运行 `p221_near.py`**，生成后面三个 Singular 脚本都要读取的 `p221_near.sing`。原报告末尾的命令表未单列这一依赖。三个 Singular 进程均从 `III/normal/` 开始，以便找到该相对路径。79 是命令索引。

```bash
(
  set -e
  cd III
  python normal/greedy_gens.py '((3,0),(2,1),(5,0))' '(2,7)' 600
  python normal/p221_setup2.py
  python normal/p221_near.py
)
(
  set -e
  cd III/normal
  Singular -q p221_near_step.sing
  Singular -q p221_Sbar.sing
  Singular -q p221_cyclic.sing
)
(
  set -e
  cd III
  python normal/p221_integrality.py
  python normal/integrality600check.py
  python normal/generation_check.py p221 600
  python normal/generation_check.py p23 600
)
```

`p221_integrality.py` 的原始 K=420；最后一行权 (0,15) 的相关秩为 444，小样本下的失败不足以排除该生成元。附带的 600 点复算对同一检验给出 True。以 600 点分别检查两个顶点，得到修正的嵌入维数各为 8。/ The original K=420 integrality run lacks room for the last weight. The 600-point supplement tests the same ten far ratios with room above rank 444. `generation_check.py` is a separate generation test at each fixed point.

## 来源与适用范围 / Provenance

- **报告原文件。** Part II 的 Python 和 Part III 的 Python、Singular 脚本据 PDF 中可见的清单恢复，包括缩进、分页折行和排版引号。地图中的函数摘录和命令索引已在上面标明。原作者早期的完整源码归档未作为此复算的输入；这里提供的是可执行的恢复版本。
- **补写的依赖。** Part III 只给出了部分早期辅助函数。为使这些调用可运行，`quot_degrees.py` 对移位矩阵、截断多项式矩阵和奇次单项式枚举作了补写；`quot_sections.py` 补写了有限域行消元。`verify_chi5.py` 来自所给阅读地图 PDF 内嵌的独立 Python 附件。
- **复算改动。** 制表输出路径改为项目相对位置；高内存和长时间步骤在正文注明了实际使用的替代驱动。随机采样及模素数行消元给出指定样本和数域上的结果。判据的精确证明、特征零符号恒等式、有限域迹模型和据此作的猜想在随附讲解中分别标明。
- **Provenance in English.** The runnable listings were transcribed from the supplied PDF and repaired where typesetting affected code. The earlier project ZIP was unavailable. Chart helpers and finite-field elimination absent from the excerpts were reconstructed. The exact rank-five verifier is the separate embedded attachment. Replay-specific alternatives are identified at the commands that use them. Rebuilding caches may change sampled matrices or timings even when all computed ranks agree.
