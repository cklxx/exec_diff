# exec_diff

对称的 A/B 执行过程白盒对比工具。A、B 是同一 workload 下的两套可替换组件或产品配置。

`exec_diff` 在评分前确定两层对应关系：

- 双星型线程匹配：形成所有指标共享的线程列。
- 整行执行匹配：在 A/B 之间形成所有指标共享的一对一轮次指派。

每个指标输出三个 `distance`：A 组内全部无序轮次对均值、B 组内全部无序轮次对均值、共同指派轮次对的跨组均值。交换 A/B 只会交换前两个值，跨组值不变。

## 指标

| MetricId | 特征 | 距离算法 |
| --- | --- | --- |
| `callwatch_stack_distance` | 调用栈及次数 | `FeaturewiseGini` |
| `callwatch_call_order_distance` | 完整调用序列 | `StructuralDiff` |
| `nsys_structure_distance` | 线程事件序列 | `StructuralDiff` |

默认缺失规则：某一列只有一侧存在线程时记 `1`，两侧都缺失时该列不进入均值分母；两侧都没有线程时轮次距离为 `0`。真实空线程与未匹配线程不同。

## 安装

核心包只依赖 Python 标准库，要求 Python 3.10+。

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[rp-expr,dev]"
```

`StructuralDiff` 使用 [`lixinqi/rp_expr`](https://github.com/lixinqi/rp_expr)。未安装该依赖时，只有不使用 `StructuralDiff` 的请求可以运行。

## 使用

运行准备好的请求：

```bash
exec-diff examples/sample_input.json --format markdown
exec-diff request.json --thread-matcher MatchThreadByStackSeq
exec-diff request.json --execution-matcher MatchExecutionByNsysTimeline
```

从采集目录直接运行：

```bash
exec-diff from-dir ./eval_bundle \
  --format markdown \
  --save-request ./eval_bundle/request.json \
  --output ./eval_bundle/report.md
```

目录中的每次执行需要一对文件：

```text
a_0_callwatch.json   a_0_nsys.json
a_1_callwatch.json   a_1_nsys.json
b_0_callwatch.json   b_0_nsys.json
b_1_callwatch.json   b_1_nsys.json
```

支持 `*_cw.json`、`*_callwatch.json` 和 `.nsys-rep`、`.sqlite`、`*_nsys.json`、`.jsonl(.gz)`。A/B 两组至少各有两次完整执行。

导出两条 nsys 轨迹的 Perfetto 对比：

```bash
exec-diff perfetto a_0.nsys-rep b_0.nsys-rep -o compare.perfetto.json.gz
```

### 选择是否保留库内 CUDA 调用

对比真卡与 Mock 时，`--nsys-library-filter` 对整个目录的 A、B 两组生效。Perfetto 对传入的一对轨迹应用相同规则。

| 取值 | 行为 |
|---|---|
| `off`（新默认值） | 双方保留库内调用。仍执行 CUDA API 白名单和别名归一化。 |
| `on` | 仅对每份输入都标记的库过滤内部调用，适合比较库外的调用路径。 |
| `legacy` | 复现旧版结果，保留原有 CUPTI 单侧过滤和 cuDNN 推断。 |

```bash
exec-diff from-dir ./eval_bundle --nsys-library-filter off
exec-diff from-dir ./eval_bundle --nsys-library-filter on
exec-diff perfetto a_0.sqlite b_0.sqlite --nsys-library-filter on -o filtered.json.gz
```

`on` 按库名取所有执行的交集。例如，两边均标记 cuBLAS，只有一边标记 cuDNN，此时两边都过滤 cuBLAS 内部调用，保留 cuDNN 调用。程序会提示哪些库的标记不完整。

- SQLite 和导出的 `.nsys-rep` 使用同一进程、同一线程的 cuBLAS、cuDNN、NCCL NVTX 区间。仅当一次 API 调用完整落入单个区间时才过滤。缺少边界时保留该调用。
- JSONL 识别 `cublas_internal`、`cudnn_internal`、`nccl_internal` 流。两个新模式均不凭 GPU kernel 名或清零字节数推断来源。
- Python 接口使用 `nsys_library_filter="on"`。建议用 `discover_request_from_dir` 一起读入各轮。单文件接口只能看到当前文件的标记。
- `on` 需要 `canonical_cuda` 原始轨迹。已保存的请求和准备好的时间线 JSON 缺少区间信息，切换模式时请从原始采集重新生成请求。

## 请求格式

请求顶层包含 `result`、`spec`，以及可选的 `thread_matcher`、`execution_matcher`。`result.a` 和 `result.b` 各包含 N 个完整 `ExecResult`。

完整可运行请求见 [`examples/sample_input.json`](examples/sample_input.json)。其中：

- `callwatch.thread_id2stack_sets` 保存每个线程的 `stack_counts` 与完整 `stack_seq`。
- `nsys.row2timeline_data` 支持 `thread:pid:tid` 与 `raw:row_uid` 键。
- `raw` 行只保留为参考，不参与线程匹配和评分。

## 验证

```bash
ruff check src tests
mypy src
pytest -v
```
