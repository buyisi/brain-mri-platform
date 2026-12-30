# Windows 运行入口

所有脚本按自身所在位置解析项目根目录。下列命令可从项目根目录的 PowerShell 执行。启动脚本前需安装[运行环境](../docs/开发与复现.md)。

## 本机服务

| 命令 | 功能 |
| --- | --- |
| `.\start.cmd` | 启动 MySQL、Spring Boot、FastAPI 和 Vue，打开病例列表。 |
| `.\stop.cmd` | 请求当前项目的本机平台正常退出，保留数据库和影像。也可在启动窗口按 Ctrl+C。 |
| `.\scripts\start-viewer.cmd` | 启动独立 DICOM 阅片页，不写入病例库。 |
| `.\scripts\start-inference.cmd` | 打开独立的四通道推理页，结果临时存放。 |
| `.\scripts\start-cases.cmd` | 启动病例管理服务，打开后端接口验收页。 |
| `.\scripts\start-dicom.cmd` | 打开 DICOM 工作流。缺少选模记录和基线权重时仅提供阅片与病例管理。 |

独立阅片和独立推理使用 `dev.py`，在对应窗口按 Ctrl+C 停止。其余本机入口通过 `case_server.py` 启动，服务就绪后可以用 `.\stop.cmd` 停止。切换权重前请等待原服务完全退出。

## 2D 基线实验

| 命令 | 已有报告时 | 没有报告时 |
| --- | --- | --- |
| `.\scripts\preprocess.cmd` | 打开 `outputs/step3/qc/index.html` | 从 `archive/` 读取 BraTS 数据，默认按种子 42 抽取 10 名患者。 |
| `.\scripts\train.cmd` | 打开 `outputs/step4/index.html` | 有 `best.pt` 时重建报告。无权重时使用第 3 步数据训练四通道 2D U-Net，默认 12 轮、批量 8。 |
| `.\scripts\evaluate.cmd` | 打开 `outputs/step5/index.html` | 有 `results.json` 时重建报告。仅有 `selection.json` 时继续评估。首次运行时评估 `outputs/step4/best.pt`，包含验证集选阈值与测试集对照。 |

报告保留生成时的实验结果。重新计算调用当前源码，复现特定版本还需要对应的代码版本、数据划分、权重、参数与运行环境。基线评估不会读取网页当前选中的权重，也不会切换网页模型。

单独复现实验可使用一个未占用的输出路径。以下命令会实际执行预处理、训练和评估。

```powershell
$py = '.\model-service\.venv\Scripts\python.exe'
$run = 'outputs\baseline-01'
& $py -m preprocessing --source archive --out "$run\step3" --limit 10 --seed 42
& $py -m training --data "$run\step3" --out "$run\step4" --epochs 12 --batch-size 8 --seed 42
& $py -m evaluation --data "$run\step3" --weights "$run\step4\best.pt" --out "$run\step5"
```

## 实验权重

以下入口校验已训练的权重和对照记录，再为本次进程指定模型。切换模型不会修改默认选模记录或历史报告。可在命令后附加 `--verify-only` 只校验文件。

| 命令 | 权重目录 |
| --- | --- |
| `.\scripts\start-experiment.cmd 104` | `outputs/expanded-v1/`，默认参数 |
| `.\scripts\start-304.cmd` | `outputs/expanded-v2/` |
| `.\scripts\start-sampling.cmd` | `outputs/sampling-v1/` |
| `.\scripts\start-experiment.cmd hard-negative` | `outputs/hard-negative-v1/` |
| `.\scripts\start-experiment.cmd guarded` | `outputs/hard-negative-v1/guarded/` |

2.5D 与多类别分割分别依赖配套权重和评估记录。启动后可用 `(Invoke-RestMethod http://127.0.0.1:5173/api/inference/info).modes` 查看当前加载的模式。详见[2.5D](../docs/context-25d.md)和[多类别分割](../docs/multiclass-v1.md)。

## Docker Compose

| 命令 | 功能 |
| --- | --- |
| `python deploy.py --config` | 校验本地输入和 Compose 配置，不启动容器。 |
| `.\scripts\start-docker.cmd` | 构建并启动，打开本机 8090 端口。 |
| `.\scripts\check-docker.cmd` | 在独立临时环境中校验上传、推理、报告与重启回放。 |
| `.\scripts\stop-docker.cmd` | 停止常规部署，保留数据卷。 |

常规 Docker 部署和本机开发环境分别存储数据。部署前请核对[输入条件](../README.md#docker-compose-部署)。
