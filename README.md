# AI Matting — 智能扣图工具

基于 BiRefNet 的自动背景去除工具，支持 SAM 点击分割和 Grounding DINO 文本描述扣图。

## 功能

| 命令 | 功能 | 依赖 |
|---|---|---|
| `matting auto` | 自动去除背景 | 基础安装即可 |
| `matting click` | 点击图片中的物体，自动分割 | 需 `[full]` |
| `matting text` | 输入文字描述扣图（如 "a person"） | 需 `[full]` |

## 安装

### 前置要求

- Python >= 3.10
- pip

### Ubuntu / Debian

```bash
# 安装 Python 和 pip（如已安装可跳过）
sudo apt update
sudo apt install python3 python3-pip python3-venv -y

# 克隆项目
git clone <repo-url>
cd ai-matting

# （推荐）创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装依赖
pip install .

# 下载模型（~928MB）
pip install pooch
python3 -c "
import pooch
pooch.retrieve(
    'https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx',
    fname='birefnet-general.onnx',
    path='~/.cache/matting',
    progressbar=True,
)
"
```

### macOS

```bash
# 安装 Python（推荐使用 Homebrew）
brew install python@3.12

# 克隆项目
git clone <repo-url>
cd ai-matting

# （推荐）创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装依赖
pip install .

# 下载模型（~928MB）
pip install pooch
python3 -c "
import pooch
pooch.retrieve(
    'https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx',
    fname='birefnet-general.onnx',
    path='~/.cache/matting',
    progressbar=True,
)
"
```

### Windows

```powershell
# 1. 安装 Python
# 从 https://www.python.org/downloads/ 下载并安装 Python >= 3.10
# 安装时勾选 "Add Python to PATH"

# 2. 克隆项目
git clone <repo-url>
cd ai-matting

# 3. （推荐）创建虚拟环境
python -m venv venv
venv\Scripts\activate

# 4. 安装依赖
pip install .

# 5. 下载模型（~928MB）
pip install pooch
python -c "
import pooch
pooch.retrieve(
    'https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx',
    fname='birefnet-general.onnx',
    path=str(Path.home() / '.cache' / 'matting'),
    progressbar=True,
)
"
```

### 安装完整版（支持点击和文本扣图）

如需使用 `click` 和 `text` 命令，需额外安装 PyTorch 和 SAM：

```bash
# 先安装 PyTorch（根据系统选择命令）
# https://pytorch.org/get-started/locally/

# 然后安装 full 依赖
pip install ".[full]"
```

## 使用

```bash
# 自动扣图（最常用）
matting auto input.jpg output.png

# 点击扣图（指定坐标）
matting click input.jpg output.png -x 300 -y 200

# 点击扣图（交互模式，用鼠标点击）
matting click input.jpg output.png

# 文本扣图
matting text input.jpg output.png "a person"
```

## 模型说明

使用 [BiRefNet](https://github.com/zhengpeng7/BiRefNet) (Bilateral Reference Network) 进行高精度背景去除。模型文件自动下载到 `~/.cache/matting/birefnet-general.onnx`。
