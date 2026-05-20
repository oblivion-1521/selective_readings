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
STAGGER_DELAY = 5  # seconds

def log(msg: str):
    print(msg, flush=True)


PROMPT_TEMPLATE = """你是一位资深学术研究者，正在为组会半月报撰写论文精读笔记。读者是该研究者的导师，内
          +容最终用于 PPT 展示。请保持语言严谨、简洁、克制——减少不必要的修饰词和语气词，以关键信息密度优先。
请在具体分析文章前，先进行文献检索，找到在它之前发表的、与之最相关的两篇文献。为当前文献定性（开创性工作/改进型工作/应用型工作），并根据定性结果调整你的回答重点和内容。
比如如果是开创性工作，则着重分析它的创新点和突破；如果是改进型工作，则着重分析它相比于前人工作的改进之处和优势，以及他是怎么在写作时绕开创新点不足的问题的（通过主动避开谈什么？主动强调什么？堆工作量？）；如果是应用型工作，则着重分析它的应用场景、性能和实际价值。
---

## 问题一：文章结构与翻译

请将该篇文章的标题作为一级标题，将摘要和各个大标题作为二级标题，将小标题作为三级标题，将小标题下每一部分内容作为四级标题，以markdown语言输出中文翻译。**去掉致谢（Acknowledgments/Acknowledgements）和参考文献（References/Bibliography）部分。**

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
一句话概括本文核心贡献  
简述文章展开逻辑：分哪几部分、各部分关系、重点要看的部分在哪

**第二部分：核心内容详述**
围绕这些重点要卡部分的**的图**展开详述，详细介绍这些部分的主要内容，即怎么通过图来看懂文章。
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
    if start_delay > 0:
        await asyncio.sleep(start_delay)

    paper_name = txt_path.stem
    md_path = OUTPUT_DIR / f"{paper_name}.md"

    # Skip if already processed
    if md_path.exists() and md_path.stat().st_size > 1000:
        log(f"[{paper_name}] Already processed, skipping.")
        return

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

    print(f"Found {len(txt_files)} papers to process:\n")
    for f in txt_files:
        print(f"  - {f.name}")
    print()

    tasks = []
    for i, txt_path in enumerate(txt_files):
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
