"""命令行入口"""
import click

from . import auto as auto_module
from . import click as click_module
from . import text as text_module


@click.group()
def main():
    """AI 智能扣图工具 - 支持自动扣图、点击扣图和文本描述扣图"""


@main.command()
@click.argument("input", type=click.Path(exists=True))
@click.argument("output", type=click.Path())
def auto(input, output):
    """自动去除图片背景（无需用户交互）"""
    try:
        result = auto_module.remove_background(input, output)
        click.echo(f"完成: {result}")
    except Exception as e:
        click.echo(f"失败: {e}", err=True)


@main.command(name="click")
@click.argument("input", type=click.Path(exists=True))
@click.argument("output", type=click.Path())
@click.option("-x", "--x", type=int, default=None, help="点击的 X 坐标")
@click.option("-y", "--y", type=int, default=None, help="点击的 Y 坐标")
@click.option("--no-show", is_flag=True, help="不显示结果窗口")
def click_cmd(input, output, x, y, no_show):
    """点击图片中的物体，自动分割并标注边缘"""
    point = (x, y) if x is not None and y is not None else None
    try:
        result = click_module.segment_by_click(input, output, point, show=not no_show)
        click.echo(f"完成: {result}")
    except Exception as e:
        click.echo(f"失败: {e}", err=True)


@main.command(name="text")
@click.argument("input", type=click.Path(exists=True))
@click.argument("output", type=click.Path())
@click.argument("prompt", type=str)
@click.option("--box-threshold", default=0.3, help="检测框置信度阈值 (0-1)")
@click.option("--text-threshold", default=0.25, help="文本匹配阈值 (0-1)")
def text_cmd(input, output, prompt, box_threshold, text_threshold):
    """根据文本描述分割物体（如 'a person', 'a cat'）"""
    try:
        result = text_module.segment_by_text(input, output, prompt, box_threshold, text_threshold)
        click.echo(f"完成: {result}")
    except Exception as e:
        click.echo(f"失败: {e}", err=True)


if __name__ == "__main__":
    main()
