# `umbrella-album-day` 参数与配置说明

本文件规定 `scripts/render.py` 接受的完整 JSON 参数、默认值、错误码与随包资产清单。

## 1. JSON 字段规范

| 字段 | 类型 | 必填 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `photos` | `string[]` | 是 | — | 1～2 张工作区相对路径：`photos[0]` 为下半幅主图，`photos[1]` 为上半幅雨伞伞面图；仅传 1 张时自动复用并错开焦点。 |
| `text` | `string[]` | 否 | `["Color", "Walk"]` | 2 组短词，默认纯英文（仅用户明确要求时支持中文兜底），每组在上下两区各排布 1 次。 |
| `focus` | `number[][]` | 否 | `[[0.50,0.36],[0.50,0.45]]` | 归一化取景焦点 `[fx, fy]`（0～1），防止裁切人脸。 |
| `canopy_focus` | `number[]` | 否 | `[0.50, 0.45]` | 单独覆盖伞面照片焦点（亦兼容 `canopyFocus`）。 |
| `split_y` | `number` | 否 | `0.50` | 上下分界比例，范围 `[0.36, 0.64]`（亦兼容 `splitY`）。 |
| `mask` | `string` | 否 | `null` | 下半幅主图的同尺寸前景遮罩路径（兼容 1/L、等通道 RGB、RGBA/LA）。未传时自动启用随包离线模型 `assets/seg_model.npz` 避让人脸。 |
| `sky_palette` | `object` | 否 | `{"center":"#d7e7f6","mid":"#a7c6e4","edge":"#7aa0ca","handle":"#2c2e3b"}` | 上半幅径向天空与伞骨弯柄色板。 |
| `star_palette` | `object` | 否 | `{"white":"#ffffff","accent":"#4bb2ff"}` | 四角星芒主白与冰蓝高亮色（亦兼容 `starPalette`）。 |
| `font_style` | `string` | 否 | `"hand"` | `"hand"`（手写体）或 `"clean"`（无衬线体）；仅在用户明确指定中文文案时自动切换内置中文字体兜底。 |
| `width` / `height` | `integer` | 否 | `1080` / `1440` | 输出 PNG 尺寸（3:4 竖版）。 |
| `seed` | `integer` | 否 | `42` | 确定性随机种子（控制天空颗粒去色带与微星点分布）。 |
| `output_name` | `string` | 否 | `"umbrella_album_day.png"` | 输出目录内的 PNG 文件名。 |

## 2. CLI 调用与 stdout 返回

```text
python3 '<包路径>/scripts/render.py' --out '<输出目录>' --config-json '{"photos":["input/p1.jpg","input/p2.jpg"],"text":["Color","Walk"]}'
```

同时支持 `--config <path>`（或 `--config -`）用于端外离线调试。成功时 `stdout` 输出单行 JSON：

```json
{
  "status": "success",
  "artifact": {"relative_path": "out/umbrella_album_day.png", "format": "png", "width": 1080, "height": 1440},
  "checks": {"glyph_coverage": "ok", "external_network_urls": 0},
  "visual_review": "not_performed"
}
```

## 3. 常见错误码

| `error.code` | 原因 | 处理建议 |
| :--- | :--- | :--- |
| `INVALID_CONFIG_JSON` | JSON 语法解析失败 | 检查单引号转义与双引号闭合。 |
| `MISSING_PHOTO` | 未提供 `photos` | 至少传入 1 张工作区相对路径图片。 |
| `PHOTO_NOT_FOUND` | 照片文件不存在 | 确认已投放至沙箱工作区并使用真实相对路径。 |
| `INVALID_MASK` | 遮罩尺寸不匹配、全白、空白或误传彩色图 | 校验遮罩与主图同尺寸同位置，或省略 `mask` 改用内置离线保护模型。 |

## 4. 内置开源资产与许可

- `assets/seg_model.npz`：离线轻量前景显著性模型（纯 NumPy 推理，无外网下载）。
- `assets/fonts/IndieFlower-Regular.ttf`、`assets/fonts/Inter-SemiBold.ttf`、`assets/fonts/ZCOOLKuaiLe-Regular.ttf`（仅在用户明确指定中文文案时的字形兜底）：SIL Open Font License 1.1（完整协议见 `assets/fonts/OFL.txt`）。
