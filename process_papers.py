#!/usr/bin/env python3
"""
Concurrently call the Anthropic-compatible API to process academic papers.
For each paper, answers 4 questions and writes results to output/*.md
"""

import os
import sys
import time
import asyncio
from pathlib import Path

from anthropic import AsyncAnthropic

BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
API_KEY = os.environ.get("ANTHROPIC_AUTH_TOKEN", "")
MODEL = os.environ.get("ANTHROPIC_MODEL", "deepseek-v4-pro[1m]")

INPUT_DIR = Path("/home/obliv/Projects/Tian/Paper/output/original_texts")
OUTPUT_DIR = Path("/home/obliv/Projects/Tian/Paper/output/md_files")

# Delay between starting concurrent API calls to avoid rate limiting
STAGGER_DELAY = 3  # seconds

def log(msg: str):
    print(msg, flush=True)


PROMPT_TEMPLATE = """你是一位资深学术研究者，正在为组会半月报撰写论文精读笔记。读者是该研究者的导师，内
          +容最终用于 PPT 展示。请保持语言严谨、简洁、克制——减少不必要的修饰词和语气词，以关键信息密度优先。

请在具体分析文章前，先进行文献检索，找到在它之前发表的、与之最相关的两篇文献，分别对于每篇找到的文献，用一句简短、精炼、准确的话概括它的核心贡献和与该文章的关系（后面在“创新点”问题中再详细展开）。
中文完成后，另起一行 `**English Translation**` 输出该小部分的英文翻译。

---
## 问题零：背景知识

如果我是一位研究方向跟本篇论文研究方向不同的读者，想要学习这篇文章核心创新点涉及到的部分。请给出一些跟核心创新点强相关的可能需要的基本背景知识。

输出格式示例：
Machine Unlearning（尤其是参数高效/局部更新类方法）建立在“知识在LLM中是如何存储和定位的”这一理论基础之上。
- 核心概念：
  - FFN作为Key-Value存储器（Key-Value Memories）：理解为什么大家喜欢去FFN里找事实知识[2][5]。
- 必读奠基论文：
  - Transformer Feed-Forward Layers Are Key-Value Memories (EMNLP 2021) —— 奠定了将FFN视为记忆体的理论。
  - Locating and Editing Factual Associations in GPT (ROME, NeurIPS 2022) —— 经典的模型编辑（Model Editing）工作，展示了如何精确定位和重写特定事实。
  - MEMIT (Meng et al., 2023) —— ROME的多样本升级版。
问题零不用输出英文翻译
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
- 核心贡献：提出并验证了一种“电路-电化学耦合”设计策略，通过构建全弹性体三层架构（SIRES），在本征可拉伸体系中主动补偿应变对电化学信号的干扰，实现了在大形变下对多模态分子信号的定量、高保真读取。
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
从 Introduction 中截取 1–2 段写得特别出色的论证（每
+段不宜长），分析其写作逻辑和论证方式。若为延续性工作，额外分析作者如何通过叙事策略绕开创新点重合问题，构建自己的贡献主张。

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
- 潜在问题： 机器遗忘的一大核心安全指标是“抗恢复性”。由于NeuMuter并没有真正擦除（Erase）模型权重中的任何数值，而仅仅是通过一个掩码去“软调节（Scale Down）”输出激活值，这种被抑制的记忆是否真的消失了？
- 审稿人问题： 如果攻击者（或用户）在使用该模型时，对其进行微小的低成本微调（例如LoRA微调几个Step），或者使用特定的越狱提示词（Jailbreak Prompts），这些被“静音”的神经元是否很容易被重新激活，从而重新吐出敏感数据？论文在这方面的稳健性评估稍显薄弱。
**（2）对启发式阈值（ϵ）选择的敏感度问题**
- 潜在问题： 论文在识别出哪些神经元需要被修改时，使用了一个启发式（Heuristic）的能量积累阈值 ϵ（将所有掩码排序，按绝对值从小到大累加，直到累加能量不超过总能量的5%作为阈值）。
- 审稿人问题： 5%这个阈值在不同规模的模型（125M到7B甚至更大）、不同的遗忘样本量下是否足够稳健？论文缺少关于这个能量比例（例如从1%到20%变化时）对遗忘效果和下游任务性能影响的详尽消融实验（Sensitivity Analysis）。
---

以下是论文的完整文本：

{paper_text}
"""


def load_extracted_text(txt_path: Path) -> str:
    with open(txt_path, "r", encoding="utf-8") as f:
        return f.read()


async def call_api(client: AsyncAnthropic, paper_text: str, max_retries: int = 3) -> str:
    prompt = PROMPT_TEMPLATE.format(paper_text=paper_text)

    for attempt in range(max_retries):
        try:
            response = await client.messages.create(
                model=MODEL,
                max_tokens=16384,
                temperature=0.3,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )
            content_blocks = response.content
            result = ""
            for block in content_blocks:
                if block.type == "text":
                    result += block.text
            return result

        except asyncio.CancelledError:
            # Re-raise cancellation so the caller block propagates it (terminates requests on server)
            raise
        except Exception as e:
            log(f"    Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                wait = (attempt + 1) * 30
                log(f"    Waiting {wait}s before retry...")
                await asyncio.sleep(wait)
            else:
                raise


async def process_paper(txt_path: Path, start_delay: float = 0) -> None:
    """Process a single paper. Called from an asyncio task."""
    paper_name = txt_path.stem
    md_path = OUTPUT_DIR / f"{paper_name}.md"

    # Skip if already processed
    if md_path.exists() and md_path.stat().st_size > 1000:
        log(f"[{paper_name}] Already processed, skipping.")
        return

    if start_delay > 0:
        await asyncio.sleep(start_delay)

    log(f"[{paper_name}] Loading text...")
    paper_text = load_extracted_text(txt_path)

    # Truncate if too long (leave room for prompt template ~2000 chars)
    max_paper_chars = 900_000 - 2000
    if len(paper_text) > max_paper_chars:
        log(f"[{paper_name}] Warning: truncating from {len(paper_text)} to {max_paper_chars} chars")
        paper_text = paper_text[:max_paper_chars]

    # Each task creates its own client or handles its own closure implicitly inside AsyncAnthropic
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
            log(f"[{paper_name}] Request cancelled.")
            raise
        except Exception as e:
            log(f"[{paper_name}] ERROR: {e}")
            error_path = OUTPUT_DIR / f"{paper_name}.error.txt"
            with open(error_path, "w") as f:
                f.write(f"Error: {e}\n")


async def main_async():
    if not API_KEY:
        print("Error: ANTHROPIC_AUTH_TOKEN not set", flush=True)
        sys.exit(1)

    print(f"Using API: {BASE_URL}")
    print(f"Using model: {MODEL}")
    print(f"Stagger delay between calls: {STAGGER_DELAY}s\n")

    txt_files = sorted(INPUT_DIR.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {INPUT_DIR}")
        sys.exit(1)

    files_to_process = []
    for f in txt_files:
        md_path = OUTPUT_DIR / f"{f.stem}.md"
        if md_path.exists() and md_path.stat().st_size > 1000:
            print(f"[{f.stem}] Already processed, skipping.")
            continue
        files_to_process.append(f)
        
    if not files_to_process:
        print("No new papers to process.")
        sys.exit(0)

    print(f"\\nFound {len(files_to_process)} papers to process:\\n")
    for f in files_to_process:
        print(f"  - {f.name}")
    print()

    tasks = []
    for i, txt_path in enumerate(files_to_process):
        delay = i * STAGGER_DELAY
        task = asyncio.create_task(process_paper(txt_path, delay), name=txt_path.stem)
        tasks.append(task)

    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        print("\n[Ctrl+C detected] Cancelling all pending API requests...", flush=True)
        # All tasks receive CancelledError and httpx closes the sockets,
        # which acts as setting off a server side abort in DeepSeek/Anthropic
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    print(f"\n{'='*60}")
    print("All done!")
    print(f"Output files in: {OUTPUT_DIR}")
    for md_file in sorted(OUTPUT_DIR.glob("*.md")):
        print(f"  - {md_file.name}")


def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\nScript terminated by user.", flush=True)


if __name__ == "__main__":
    main()
