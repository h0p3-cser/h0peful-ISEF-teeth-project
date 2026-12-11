"""Command-line interface for single-surface red fluorescence measurement."""

import argparse
import json
from pathlib import Path


def add_arguments(parser):
    actions = parser.add_subparsers(dest='stage2_action', required=True)
    index = actions.add_parser('index', help='从采集文件名生成待复核的原图清单')
    index.add_argument('--images', type=Path, required=True)
    index.add_argument('--out', type=Path, required=True, help='新的 CSV 文件')
    example = actions.add_parser('init-settings', help='写出可按开发数据调整的示例配置')
    example.add_argument('--out', type=Path, required=True, help='新的 JSON 文件')
    segment = actions.add_parser('segment', help='按每张原图的目标牙框运行 SAM 2.1，导出单牙掩膜和可复核的清单')
    segment.add_argument('--weights', type=Path, default=Path('models/sam2.1_t.pt'), help='本地 SAM 权重')
    segment.add_argument('--background-points', type=Path, help='可选 JSON，按图号记录需要排除的邻牙或背景点')
    train = actions.add_parser('train', help='用开发受试者的人工牙面轮廓训练轻量 U-Net')
    train.add_argument('--epochs', type=int, default=20)
    train.add_argument('--size', type=int, default=192)
    train.add_argument('--batch-size', type=int, default=4)
    train.add_argument('--seed', type=int, default=7301)
    references = actions.add_parser('references', help='在标定红区阈值前导出各牙面的参考红绿比及来源')
    references.add_argument('--settings', type=Path, required=True)
    ref_source = references.add_mutually_exclusive_group()
    ref_source.add_argument('--model', type=Path, help='使用 Stage 2 的 U-Net 牙面权重')
    ref_source.add_argument('--sam-teeth', action='store_true', help='统一使用 segment 导出的 SAM 牙面')
    calibrate = actions.add_parser('calibrate', help='用开发受试者的人工红区标定并锁定增强阈值')
    sweep = actions.add_parser('area-sweep', help='从固定组的刷前后共同牙面面积曲线探索增强阈值')
    for command in (calibrate, sweep):
        command.add_argument('--settings', type=Path, required=True)
        source = command.add_mutually_exclusive_group(required=True)
        source.add_argument('--model', type=Path, help='train 生成的牙面权重')
        source.add_argument('--manual-teeth', action='store_true', help='显式用人工牙面检查测量方法')
        source.add_argument('--sam-teeth', action='store_true', help='使用 segment 导出的单牙掩膜')
    analyze = actions.add_parser('analyze', help='使用锁定的方法导出逐图测量和三项分析')
    analyze.add_argument('--lock', type=Path, required=True)
    analyze.add_argument('--model', type=Path, help='与标定时一致的牙面权重')
    repeat = actions.add_parser('repeatability', help='按 7.1 读取每个部位归档的白光及 QLF 双帧，计算完整牙面的重复性')
    repeat.add_argument('--manifest', type=Path, required=True, help='带目标牙面掩膜的完整照片清单')
    repeat.add_argument('--screened', action='store_true', help='显式复现早期带像素与图像筛选的 QLF 试算')
    repeat.add_argument('--settings', type=Path, help='早期 --screened 试算使用的质控配置')
    repeat.add_argument('--out', type=Path, required=True, help='新的实验一结果目录')
    repeat.add_argument('--threshold', type=float, required=True, help='相对本张牙面红绿比中位数的增强百分比')
    repeat.add_argument('--sensitivity', type=float, nargs='*', default=[], help='附加展示阈值')
    repeat.add_argument('--position', type=int, default=1, help='本次分析选用的定位号')
    exposure = actions.add_parser('normalize-exposure', help='用原片快门和 ISO 统一 7.1 照片的曝光基准')
    exposure.add_argument('--manifest', type=Path, required=True, help='原片和牙面掩膜清单')
    exposure.add_argument('--out', type=Path, required=True, help='新目录，保存 16 位 PNG 和派生清单')
    exposure.add_argument('--position', type=int, default=1)
    v2 = actions.add_parser('v2', help='用 V2 图像标注包和全部采集帧运行三个实验')
    v2.add_argument('--bundle', type=Path, required=True)
    v2.add_argument('--pairings', type=Path, help='按图号补充原索引未分组的视角、帧号和成像类别')
    v2.add_argument('--arch-masks', type=Path, help='已有的手持和装置白光牙弓掩膜目录')
    v2.add_argument('--prompts', type=Path, help='按图号记录的手持和装置白光牙弓提示')
    v2.add_argument('--weights', type=Path, default=Path('models/sam2.1_t.pt'))
    v2.add_argument('--threshold', type=float, default=20.)
    v2.add_argument('--match-exposure', action='store_true', help='按同视角固定 QLF 的最低等效曝光统一刷前后尺度')
    v2.add_argument('--out', type=Path, required=True)
    study = actions.add_parser('v2-study', help='按研究清单运行全部 V2 受试者，并汇总三项结果')
    study.add_argument('--study', type=Path, required=True)
    study.add_argument('--data-root', type=Path, required=True)
    study.add_argument('--out', type=Path, required=True)
    study.add_argument('--weights', type=Path, default=Path('models/sam2.1_t.pt'))
    study.add_argument('--verify', action='store_true', help='比对冻结的输入指纹和逐表结果')
    demo = actions.add_parser('demo-v2', help='生成纯合成图像并运行 V2 三项实验')
    demo.add_argument('--out', type=Path, required=True)
    demo.add_argument('--subjects', type=int, default=2)
    fetch = actions.add_parser('fetch-sam', help='下载并校验 SAM 2.1 tiny 权重')
    fetch.add_argument('--out', type=Path, default=Path('models/sam2.1_t.pt'))
    for command, output in [
        (train, '新的模型文件'),
        (segment, '新的分割结果目录'),
        (references, '新的参考表 CSV'),
        (calibrate, '新的参数 JSON'),
        (sweep, '新的面积曲线与选阈值结果目录'),
        (analyze, '新的结果目录'),
    ]:
        command.add_argument('--manifest', type=Path, required=True)
        command.add_argument('--out', type=Path, required=True, help=output)
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')


def run(args):
    from .data import index_images, new_output, read_index

    if args.stage2_action == 'init-settings':
        resource = Path(__file__).with_name('config') / 'stage2.example.json'
        with new_output(args.out) as output:
            output.write_bytes(resource.read_bytes())
        return dict(settings=str(args.out))
    if args.stage2_action == 'index':
        return index_images(args.images, args.out)
    if args.stage2_action == 'v2':
        from .v2 import run_v2

        return run_v2(
            args.bundle, args.out, args.threshold, arch_masks=args.arch_masks,
            prompts_path=args.prompts, weights=args.weights, pairings_path=args.pairings,
            match_exposure=args.match_exposure,
        )
    if args.stage2_action == 'v2-study':
        from .v2_study import run_study

        return run_study(args.study, args.data_root, args.out, weights=args.weights, verify=args.verify)
    if args.stage2_action == 'demo-v2':
        from .v2_demo import demo_v2

        return demo_v2(args.out, args.subjects)
    if args.stage2_action == 'fetch-sam':
        from .model_assets import fetch_sam

        return fetch_sam(args.out)
    unpartitioned = ('references', 'segment', 'repeatability', 'normalize-exposure')
    shots = read_index(args.manifest, require_split=args.stage2_action not in unpartitioned)
    if args.stage2_action == 'normalize-exposure':
        from .exposure import normalize_exposure

        return normalize_exposure(shots, args.manifest, args.out, args.position)
    if args.stage2_action == 'repeatability':
        if not args.screened:
            from .full_tooth_repeats import full_tooth_repeats

            return full_tooth_repeats(shots, args.manifest, args.out, args.threshold, args.sensitivity, args.position)
        from .repeatability import repeatability
        if args.settings is None:
            raise ValueError('重现早期筛选试算时请提供 --settings')
        return repeatability(shots, args.manifest, args.settings, args.out, args.threshold, args.sensitivity, args.position)
    if args.stage2_action == 'segment':
        from .sam_teeth import segment_manifest

        return segment_manifest(
            shots, args.manifest, args.weights, args.out, args.device, background_points=args.background_points
        )
    if args.stage2_action == 'references':
        from .data import settings
        from .measurement import Measurement, write_references
        from .sam_teeth import manifest_method

        if args.sam_teeth and not manifest_method(shots):
            raise ValueError('清单缺少 segment 导出的 SAM 牙面掩膜')
        engine = Measurement(
            settings(args.settings), args.model, args.device, tooth_source='sam2' if args.sam_teeth else None
        )
        refs = engine.references(shots)
        with new_output(args.out) as output:
            write_references(output, refs)
        return dict(
            groups=len(refs),
            measured=sum(ref.q0 is not None for ref in refs.values()),
            output=str(args.out),
        )
    if args.stage2_action == 'train':
        from .model import train

        return train(shots, args.out, args.epochs, args.size, args.batch_size, args.seed, args.device)
    if args.stage2_action == 'calibrate':
        from .measurement import calibrate

        return calibrate(shots, args.settings, args.model, args.out, args.device, sam_teeth=args.sam_teeth)
    if args.stage2_action == 'area-sweep':
        from .area_sweep import area_sweep

        return area_sweep(shots, args.settings, args.out, args.model, args.device, sam_teeth=args.sam_teeth)
    from .workflow import analyze

    return analyze(shots, args.manifest, args.lock, args.model, args.out, args.device)


def main(argv=None):
    from . import __version__

    parser = argparse.ArgumentParser(prog='qlf-stage2', description='Stage 2 牙面红色荧光测量')
    parser.add_argument('--version', action='version', version=__version__)
    add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        parser.exit(1, f'操作未完成：{exc}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
