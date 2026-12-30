# 数据与输出协议

[项目首页](../README.md) · [模型架构](architecture.md) · [实验计划](roadmap.md)

## 训练样本

一行 JSONL 对应一个来源视频、一个片段、一条描述及其逐帧标注。以下是格式示例，路径均为占位符。

```json
{"source_id":"street_01","clip_id":"street_01_000","video":"clips/street_01.mp4","start_frame":0,"num_frames":17,"stride":1,"prompt":"红色汽车","mask_dir":"masks/red","annotation":"human"}
{"source_id":"street_01","clip_id":"street_01_000","video":"clips/street_01.mp4","start_frame":0,"num_frames":17,"stride":1,"prompt":"白色汽车","mask_dir":"masks/white","annotation":"human"}
{"source_id":"street_01","clip_id":"street_01_000","video":"clips/street_01.mp4","start_frame":0,"num_frames":17,"stride":1,"prompt":"蓝色飞机","mask_dir":"masks/absent","annotation":"human"}
```

- 片段内第 i 帧对应原视频帧号 `start_frame + i × stride`，从 0 开始。掩码文件名按原视频帧号使用八位补零 PNG，例如 `00000003.png`。
- 单通道 PNG 取 0 或 255。仅标注可见前景。多个符合描述的物体取并集。目标完全遮挡、离场或明确缺席时提供全零 PNG。
- 缺失标注不能推断为背景。默认在数据检查阶段报错。若支持稀疏标注，需显式记录有效帧，训练和评估均跳过无标注帧。
- 人工标注标记为 `human`，模型伪标签标记为 `pseudo`。伪标签另行保存来源模型、版本和审核状态。核心验证集使用人工核验的标注。
- 先按来源视频划分训练、验证、测试，再切片和生成提示词。相邻重叠片段、同源裁剪、同义改写不得跨集合。

## 样本配对

每个批次尽量包含同视频的不同指代，优先选取可见区域不同的目标。准备同类不同颜色、左右位置、关系描述、快速运动、遮挡重现、细小字幕和缺席目标。另保留同目标的同义表达，用于检查语言鲁棒性。

几何变换对视频和掩码共享参数，整段使用一致的裁剪窗口。掩码使用最近邻插值。包含“左边”的描述不能直接水平翻转，包含颜色的描述要限制颜色增强。包含动作顺序的样本禁止随意倒放。

## 输出与原图坐标

每条描述独立导出一组结果。二值 PNG 为像素级结果，JSONL 用于检索轮廓和叠加展示。示例在原始 1280 × 720 视频上展示一个矩形及下一帧目标消失的情况。

```json
{"frame_id":12,"width":1280,"height":720,"prompt":"红色汽车","bbox_xyxy":[320,120,681,411],"contours":[[[320,120],[680,120],[680,410],[320,410]]],"parents":[-1]}
{"frame_id":13,"width":1280,"height":720,"prompt":"红色汽车","bbox_xyxy":null,"contours":[],"parents":[]}
```

1. 移除补帧与空间 padding，反向映射缩放和裁剪，将 logits 恢复到原视频像素网格。裁剪范围外区域标为背景。
2. 计算 sigmoid 后按固定阈值二值化。保存无损 PNG。避免通过有损视频反推掩码。
3. 在原图二值结果上用 OpenCV 的 RETR_TREE 和 CHAIN_APPROX_SIMPLE 提取轮廓。坐标原点为左上角，点格式为 [x,y]，x 向右、y 向下。parents 与轮廓逐一对应，-1 表示根轮廓，其他值为父轮廓索引。
4. bbox_xyxy 是所有前景像素的联合外接框，左上包含、右下不包含。空帧仍保留记录。
5. 按原始帧号将半透明前景和边界叠加到原视频，保持帧顺序与时间戳。可变帧率素材应使用原始时间戳同步。
