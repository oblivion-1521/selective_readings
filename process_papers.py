#!/usr/bin/env python3
"""
Concurrently call the Anthropic-compatible API to process academic papers.
For each paper, answers 4 questions and writes results to output/*.md

核心流程：
  1. 读取 output/original_texts/ 下的 .txt 文件（由 extract_pdfs.py 从 PDF 提取）
  2. 将论文文本填入 PROMPT_TEMPLATE，构造一个包含6个问题的完整 prompt
  3. 通过 AsyncAnthropic 客户端异步调用 DeepSeek API（Anthropic 兼容端点）
  4. 过滤掉 thinking 块（模型内部推理），只保留文本输出
  5. 将结果写入 output/md_files/ 下的 .md 文件

关键设计点：
  - 异步并发：多篇论文通过 asyncio.create_task 并发处理，而非串行等待
  - 错峰启动：每篇论文间隔 STAGGER_DELAY 秒启动，避免同时触发 rate limit
  - 断点续跑：已生成的 .md 文件（>1000字节）自动跳过
  - Ctrl+C 安全取消：捕获 CancelledError，取消所有进行中的 API 请求，停止计费
"""

import os
import sys
import asyncio
from pathlib import Path

from anthropic import AsyncAnthropic

# ── API 配置 ──────────────────────────────────────────────────────────
# DeepSeek 提供了 Anthropic 兼容端点，因此可以直接使用 Anthropic Python SDK
# 通过修改 BASE_URL 指向 DeepSeek 的服务器即可
BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
API_KEY = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
# deepseek-v4-pro[1m]：1M 上下文窗口，384K 最大输出，支持 thinking（链式推理）
MODEL = os.environ.get("ANTHROPIC_MODEL", "deepseek-v4-pro[1m]")

# ── 路径配置 ──────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_DIR = SCRIPT_DIR / "output" / "original_texts"   # extract_pdfs.py 的输出目录
OUTPUT_DIR = SCRIPT_DIR / "output" / "md_files"         # 最终中文报告输出目录

# ── 并发控制 ──────────────────────────────────────────────────────────
# 错峰延迟：每篇论文启动间隔，防止多篇论文同时发起请求触发 rate limit
STAGGER_DELAY = 3  # seconds

def log(msg: str):
    """带 flush 的打印，确保在异步环境中即时输出到终端"""
    print(msg, flush=True)


# ── Prompt 模板 ────────────────────────────────────────────────────────
# 整段 prompt 分为 6 个问题（问题零到问题五），覆盖论文精读的各个维度：
#   问题零：背景知识（帮助非本方向的读者快速入门核心概念）
#   问题一：文章结构与翻译（标题、摘要、各章节的中文翻译）
#   问题二：文章主要内容（框架概览 + 核心图表解读）
#   问题三：核心创新点（为什么能发顶刊，与前人工作的本质区别）
#   问题四：收获与启发（引言分析、方法借鉴、思路拓展）
#   问题五：审稿人视角评判（从两个维度提出质疑或局限性）
# 部分问题要求输出英文翻译（**English Translation**），方便制作双语 PPT
#
# 末尾的 {paper_text} 会被实际论文文本替换，形成单条 user message 发送给 API
PROMPT_TEMPLATE = """你是一位资深学术研究者，正在为组会半月报撰写论文精读笔记。读者是该研究者的导师，内
          容最终用于 PPT 展示。请保持语言严谨、简洁、克制——减少不必要的修饰词和语气词，以关键信息密度优先。
---
## 前置任务：相关文献定位
请在具体分析文章前，先根据这篇文章中提到的文献进行文献检索，找到在它之前发表的、与之最相关的两篇文献，分别对于每篇找到的文献，用一句简短、精炼、准确的话概括它的核心贡献和与该文章的关系（后面在"创新点"问题中再详细展开）。
对于这个任务，由于你没有联网搜索功能，所以我希望你是从文章的引用中挑选文章，而不是自己幻觉生成。

如果这是一篇AI会议，则正常完成上述工作，
但如果这是一篇Nature/Science这种正刊/子刊，则不要被文章的abstract/introduction中claim的背景带着走，
而是要搜索自己的训练的知识库/你自己理解的当前的实际论文发布情况或当下该研究方向的发展动态，对论文同样的应用目前的背景形成自己的看法之后，
去自己思考能达到同样目的的其他应用方法之前做得到底怎么样、不同方法机理之间的对比，以及它们分别在应用上、它们的demo达到了一个什么样的程度。
并核实这篇文章的introduction中claim的研究背景是否和真实情况相符，是否有故意遗漏一些背景来凸显当前工作的创新性。

中文完成后，另起一行 `**English Translation**` 输出该小部分的英文翻译。

---
## 问题零：背景知识  (该问题不用输出英文翻译)

如果我是一位研究方向跟本篇论文研究方向不同的读者，想要学习这篇文章核心创新点涉及到的部分。请给出一些跟核心创新点强相关的可能需要的基本背景知识。

输出结构示例：
Machine Unlearning（尤其是参数高效/局部更新类方法）建立在"知识在LLM中是如何存储和定位的"这一理论基础之上。
- 核心概念：
  - FFN作为Key-Value存储器（Key-Value Memories）：理解为什么大家喜欢去FFN里找事实知识[2][5]。
- 必读奠基论文：
  - Transformer Feed-Forward Layers Are Key-Value Memories (EMNLP 2021) —— 奠定了将FFN视为记忆体的理论。
  - Locating and Editing Factual Associations in GPT (ROME, NeurIPS 2022) —— 经典的模型编辑（Model Editing）工作，展示了如何精确定位和重写特定事实。
  - MEMIT (Meng et al., 2023) —— ROME的多样本升级版。

---

## 问题一：文章结构与翻译

请将该篇文章的标题作为一级标题，将摘要和各个大标题作为二级标题，将小标题作为三级标题，将小标题下每一部分内容作为四级标题，
以markdown语言输出中文翻译。**去掉致谢（Acknowledgments/Acknowledgements）和参考文献（References/Bibliography）部分。**

格式要求：
- 一级标题用 `#`
- 二级标题用 `##`
- 三级标题用 `###`
- 四级标题用 `####`
- 在四级标题下用段落文字翻译该部分的核心内容.只翻译最核心的部分即可，不核心的部分不译，只保留标题即可。

---

## 问题二：文章主要内容

- 先输出第一部分，用于搭建文章的框架（先一句话概括这篇文章在讲什么，再简述文章是怎么展开的，分成了哪几个部分，哪些是重点要看的）
- 再输出第二部分：再围绕这些重点要看的部分的图，详细介绍这些部分的主要内容，即怎么通过图来看懂文章。
不要大图中的每一个小图都讲，而是只拿出少数几个（1-3个）最最重要的小图出来讲，其他可以带过或直接不说。
中文完成后，另起一行 `**English Translation**` 输出该部分的英文翻译。

分两部分输出：

**第一部分：框架概览**
一句话概括本文核心内容
简述文章展开逻辑：分哪几部分、各部分关系、重点要看的部分在哪

输出结构示例：
- 核心贡献：提出并验证了一种"电路-电化学耦合"设计策略，通过构建全弹性体三层架构（SIRES），在本征可拉伸体系中主动补偿应变对电化学信号的干扰，实现了在大形变下对多模态分子信号的定量、高保真读取。
- 引言：指向当前可穿戴无声言语系统的三大临床转化瓶颈（患者验证缺失、交互碎片化、表达机械无情感）
- 结果：系统硬件设计、核心的Token级语音解码范式、基于脉搏的情绪状态解码、作为智能核心的LLM代理框架，最后通过性能指标和用户满意度验证系统有效性
- 讨论：系统优势与未来方向。
- 重点需关注部分：Token级语音解码和LLM代理。前者是系统实现连续交互的技术基石，后者是弥补硬件局限、提升用户体验的智能化包装核心。
**注意**：根据文章实际展开方式来列bullet points，以上只是示例输出的结构而非输出的内容。

**第二部分：核心内容详述**
围绕这些重点部分的**图**展开详述，详细介绍这些部分的主要内容，即怎么通过图来看懂文章。
注：不要大图中的每一个小图都讲，而是只拿出少数几个（1-3个）最最重要的小图出来讲，其他可以带过或直接不说。
注意：PDF 图片未被提取，请基于正文中对图表的描述文字和图注进行分析

中文完成后，另起一行 `**English Translation**` 输出该部分的英文翻译。
---

## 问题三：文章的核心创新点

不要简单罗列创新点。核心问题：为什么这篇文章能发顶刊/子刊，而别的类似文章就不行？
依次回答：
1. 前人工作做到了什么程度（天花板在哪）
2. 本文突破的性质（范式突破 / 方法创新 / 工程极限推进 / 工作量堆砌）
3. 若为延续性工作，判断其实质性贡献与策略性包装各自的占比

中文完成后，另起一行 `**English Translation**` 输出该部分的英文翻译。
---

## 问题四：收获与启发

请从以下几个方面进行分析：

#### 4.1 引言分析
从 Introduction 中截取 1–2 段写得特别出色的论证（每段不宜长），
分析其写作逻辑和论证方式。若为延续性工作，额外分析作者如何通过叙事策略绕开创新点重合问题，构建自己的贡献主张。

#### 4.2 方法借鉴
Method 中哪些思路、技巧或实验设计值得学习（成熟可直接搬运借鉴，或别出心裁均可）。
总的架构上（行文展开和文章工作内容选择）有哪些值得借鉴的地方

#### 4.3 思路拓展
基于本文，可延伸的研究方向或可迁移到其他场景的思路。

中文完成后，另起一行 `**English Translation**` 输出该部分的英文翻译。
---

## 问题五：审稿人视角评判

从审稿人的角度来审这篇文章，可以从哪两个最主要的维度对文章提出质疑或指出其潜在的局限性？

输出结构示例：
**（1）对遗忘安全性/稳健性（Robustness against Recovery）的质疑**
- 潜在问题： 机器遗忘的一大核心安全指标是"抗恢复性"。由于NeuMuter并没有真正擦除（Erase）模型权重中的任何数值，而仅仅是通过一个掩码去"软调节（Scale Down）"输出激活值，这种被抑制的记忆是否真的消失了？
- 审稿人问题： 如果攻击者（或用户）在使用该模型时，对其进行微小的低成本微调（例如LoRA微调几个Step），或者使用特定的越狱提示词（Jailbreak Prompts），这些被"静音"的神经元是否很容易被重新激活，从而重新吐出敏感数据？论文在这方面的稳健性评估稍显薄弱。
**（2）对启发式阈值（ϵ）选择的敏感度问题**
- 潜在问题： 论文在识别出哪些神经元需要被修改时，使用了一个启发式（Heuristic）的能量积累阈值 ϵ（将所有掩码排序，按绝对值从小到大累加，直到累加能量不超过总能量的5%作为阈值）。
- 审稿人问题： 5%这个阈值在不同规模的模型（125M到7B甚至更大）、不同的遗忘样本量下是否足够稳健？论文缺少关于这个能量比例（例如从1%到20%变化时）对遗忘效果和下游任务性能影响的详尽消融实验（Sensitivity Analysis）。
---

以下是论文的完整文本：

{paper_text}
"""


def load_extracted_text(txt_path: Path) -> str:
    """读取 extract_pdfs.py 提取的纯文本文件"""
    with open(txt_path, "r", encoding="utf-8") as f:
        return f.read()


async def call_api(client: AsyncAnthropic, paper_text: str, max_retries: int = 3) -> str:
    """
    调用 DeepSeek API（通过 Anthropic 兼容端点）生成论文精读报告。

    参数：
        client:  已初始化的 AsyncAnthropic 客户端实例
        paper_text:  论文全文（纯文本）
        max_retries: 失败重试次数，默认 3 次

    返回：
        模型生成的 markdown 格式中文精读报告

    关键机制：
        1. thinking="enabled"  → 启用链式推理（CoT），模型会先"思考"再输出
        2. output_config.effort="max" → DeepSeek 专用参数，控制思考深度为最大
           （注意：Anthropic 原生的 thinking.budget_tokens 被 DeepSeek 忽略）
        3. max_tokens=384000 → 最大输出长度，防止长报告被截断
        4. 失败指数退避重试：30s / 60s / 90s 逐次递增等待
    """
    # 将论文文本填入 prompt 模板，构造完整的用户消息
    prompt = PROMPT_TEMPLATE.format(paper_text=paper_text)

    for attempt in range(max_retries):
        try:
            # ── 核心 API 调用 ─────────────────────────────────────────
            # 使用 Anthropic SDK 的 Messages API（单轮对话）
            # SDK 内部会将此调用转换为 HTTP POST 到 BASE_URL/v1/messages
            response = await client.messages.create(
                model=MODEL,                # 模型标识，如 deepseek-v4-pro[1m]
                max_tokens=384000,          # 最大输出 token 数（该模型上限为 384K）
                temperature=0.3,            # 低温度保证输出稳定、可复现
                thinking={
                    "type": "enabled",      # 启用思考模式
                    "budget_tokens": 32768, # 思考预算（DeepSeek 实际忽略此字段，但保留以兼容）
                },
                output_config={
                    "effort": "max",        # DeepSeek 实际控制思考深度的参数："max"=最大思考量
                },
                messages=[
                    {
                        "role": "user",
                        "content": prompt,   # 包含完整 prompt 模板 + 论文全文的单条消息
                    }
                ],
            )

            # ── 响应处理 ─────────────────────────────────────────────
            # response.content 是一个 ContentBlock 列表，包含两类 block：
            #   - type="thinking"  → 模型的内部推理过程（不可见文本，仅消耗 token）
            #   - type="text"      → 模型的实际输出（我们要的内容）
            # 这里只收集 text 块，跳过 thinking 块
            content_blocks = response.content
            result = ""
            thinking_tokens = 0
            for block in content_blocks:
                if block.type == "text":
                    result += block.text
                elif block.type == "thinking":
                    # thinking 块的内容不进入最终输出，但记录其长度用于日志
                    thinking_tokens += len(getattr(block, "thinking", "") or getattr(block, "text", ""))
            if thinking_tokens:
                log(f"    (thinking: ~{thinking_tokens} tokens)")
            return result

        except asyncio.CancelledError:
            # Ctrl+C 触发的取消信号，直接向上传播，不重试
            raise
        except Exception as e:
            log(f"    Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                # 指数退避：第1次等30s，第2次等60s，第3次等90s
                wait = (attempt + 1) * 30
                log(f"    Waiting {wait}s before retry...")
                await asyncio.sleep(wait)

    raise RuntimeError(f"All {max_retries} attempts failed")


async def process_paper(txt_path: Path, start_delay: float = 0) -> None:
    """
    处理单篇论文的完整流程（异步协程）。

    流程：
        1. 检查是否已有已生成的 .md 文件 → 有则跳过（断点续跑）
        2. 等待 start_delay 秒（错峰启动，避免 rate limit）
        3. 读取 .txt 文件 → 截断超长文本 → 调用 API → 写入 .md 文件

    参数：
        txt_path:    纯文本文件路径
        start_delay: 启动前等待秒数（用于实现错峰）
    """
    paper_name = txt_path.stem
    md_path = OUTPUT_DIR / f"{paper_name}.md"

    # 断点续跑：已生成且内容 > 1000 字节的跳过
    if md_path.exists() and md_path.stat().st_size > 1000:
        return

    # 错峰延迟：不同论文的协程在不同时间点启动，避免同时冲击 API
    if start_delay > 0:
        await asyncio.sleep(start_delay)

    log(f"[{paper_name}] Loading text...")
    paper_text = load_extracted_text(txt_path)

    # 截断保护：模型上下文窗口为 1M token（≈900K 字符），
    # 减去 prompt 模板约 20000 字符，留出安全边距
    max_paper_chars = 900_000 - 20000
    if len(paper_text) > max_paper_chars:
        log(f"[{paper_name}] Warning: truncating from {len(paper_text)} to {max_paper_chars} chars")
        paper_text = paper_text[:max_paper_chars]

    # 每篇论文创建独立的 AsyncAnthropic 客户端实例
    # 使用 async with 确保请求结束后正确关闭 HTTP 连接
    # 在 Ctrl+C 时，连接关闭会触发服务端中止生成，停止计费
    async with AsyncAnthropic(
        base_url=BASE_URL,
        api_key=API_KEY,
    ) as client:
        log(f"[{paper_name}] Calling API ({len(paper_text)} chars)...")
        try:
            result = await call_api(client, paper_text)
            log(f"[{paper_name}] Got response ({len(result)} chars)")

            with open(md_path, "w", encoding="utf-8") as f:
                f.write(result)
            log(f"[{paper_name}] Saved to {md_path.name}")

        except asyncio.CancelledError:
            # 用户按 Ctrl+C → 协程被取消，向上传播
            # async with 的 __aexit__ 会自动关闭 httpx 连接，
            # 服务端检测到连接断开后会停止生成，实现停止计费
            log(f"[{paper_name}] Request cancelled.")
            raise
        except Exception as e:
            log(f"[{paper_name}] ERROR: {e}")
            error_path = OUTPUT_DIR / f"{paper_name}.error.txt"
            with open(error_path, "w") as f:
                f.write(f"Error: {e}\n")


async def main_async():
    """
    主异步入口：
        1. 扫描待处理的 .txt 文件
        2. 为每篇论文创建一个 asyncio Task，各 Task 错峰启动
        3. 通过 asyncio.gather 并发等待所有 Task 完成
        4. Ctrl+C 时优雅取消所有 Task
    """
    if not API_KEY:
        print("Error: ANTHROPIC_AUTH_TOKEN not set", flush=True)
        sys.exit(1)

    print(f"Using API: {BASE_URL}")
    print(f"Using model: {MODEL}")
    print(f"Stagger delay between calls: {STAGGER_DELAY}s\n")

    # 扫描所有 .txt 文件
    txt_files = sorted(INPUT_DIR.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {INPUT_DIR}")
        sys.exit(1)

    # 过滤：跳过已生成 .md 的论文（断点续跑）
    files_to_process = []
    for f in txt_files:
        md_path = OUTPUT_DIR / f"{f.stem}.md"
        if md_path.exists() and md_path.stat().st_size > 1000:
            continue
        files_to_process.append(f)

    if not files_to_process:
        print("No new papers to process.")
        sys.exit(0)

    print(f"\nFound {len(files_to_process)} papers to process:\n")
    for f in files_to_process:
        print(f"  - {f.name}")
    print()

    # ── 并发调度核心 ─────────────────────────────────────────────────
    # 为每篇论文创建一个 asyncio Task
    # 每个 Task 的 start_delay 逐次递增 STAGGER_DELAY 秒
    #   - 第 0 篇论文：立即启动
    #   - 第 1 篇论文：3 秒后启动
    #   - 第 2 篇论文：6 秒后启动 ...
    # 这样即使有 10 篇论文，也不会同时向 API 发送请求
    #
    # asyncio.create_task 立即调度协程（不阻塞），所有 Task 并发运行
    # asyncio.gather 等待所有 Task 完成后统一返回
    tasks = []
    for i, txt_path in enumerate(files_to_process):
        delay = i * STAGGER_DELAY
        task = asyncio.create_task(process_paper(txt_path, delay), name=txt_path.stem)
        tasks.append(task)

    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        # Ctrl+C 处理：
        # 1. 遍历所有 Task，逐一调用 .cancel()
        # 2. .cancel() 会在协程内部的 await 点抛出 CancelledError
        # 3. process_paper 中 async with AsyncAnthropic 的 __aexit__ 被触发
        #    → httpx 连接关闭 → 服务端停止生成 → 停止计费
        # 4. 最后 gather(return_exceptions=True) 收集所有协程的退出结果
        print("\n[Ctrl+C detected] Cancelling all pending API requests...", flush=True)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    print(f"\n{'='*60}")
    print("All done!")


def main():
    """
    同步入口，封装 asyncio.run() 和 KeyboardInterrupt 处理。

    asyncio.run() 内部：
      1. 创建事件循环
      2. 运行 main_async() 协程
      3. 协程完成后关闭事件循环

    KeyboardInterrupt（Ctrl+C）会在 main_async 内部被 CancelledError 捕获，
    外部这个 try/except 是兜底保护。
    """
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nScript terminated by user.", flush=True)


if __name__ == "__main__":
    main()
