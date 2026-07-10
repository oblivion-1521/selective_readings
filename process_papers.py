#!/usr/bin/env python3
"""
Concurrently call the Anthropic-compatible API to process academic papers.
Now uses a 2-call pipeline per paper:
  Call 1: 问题一 (article structure & Chinese translation) → write to .md
  Call 2: 前置任务 + 问题二~五 (analysis & critique)      → append to .md

核心流程：
  1. 读取 output/original_texts/ 下的 .txt 文件（由 extract_pdfs.py 从 PDF 提取）
  2. 通过 prompts.py 构造两次独立的 prompt
  3. 两次 API 调用之间间隔 INTER_CALL_DELAY 秒
  4. Call 1 结果写入 .md 文件（覆盖），Call 2 结果增量追加
  5. 过滤掉 thinking 块（模型内部推理），只保留文本输出

关键设计点：
  - 异步并发：多篇论文通过 asyncio.create_task 并发处理，而非串行等待
  - 错峰启动：每篇论文间隔 STAGGER_DELAY 秒启动，避免同时触发 rate limit
  - 断点续跑：已生成且包含两次调用结果（含 "问题二" 标记）的 .md 文件自动跳过
  - Ctrl+C 安全取消：捕获 CancelledError，取消所有进行中的 API 请求，停止计费
  - --trans 选项：控制是否输出英文翻译（默认不输出，减少 token 消耗）
"""

import os
import sys
import asyncio
import argparse
from pathlib import Path

from anthropic import AsyncAnthropic

from prompts import build_call1_prompt, build_call2_prompt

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

# 同一篇论文两次 API 调用之间的间隔
INTER_CALL_DELAY = 5  # seconds


def log(msg: str):
    """带 flush 的打印，确保在异步环境中即时输出到终端"""
    print(msg, flush=True)


def _is_md_complete(md_path: Path) -> bool:
    """检查 .md 文件是否包含两次 API 调用的完整结果。

    判断依据：文件存在且包含 "问题二" 标记（该标记仅出现在 Call 2 的输出中）。
    若仅有 Call 1 的结果（问题一），则视为不完整，需重新处理。
    """
    if not md_path.exists():
        return False
    if md_path.stat().st_size <= 1000:
        return False
    try:
        content = md_path.read_text(encoding="utf-8")
        return "问题二" in content
    except Exception:
        return False


def load_extracted_text(txt_path: Path) -> str:
    """读取 extract_pdfs.py 提取的纯文本文件"""
    with open(txt_path, "r", encoding="utf-8") as f:
        return f.read()


async def call_api(client: AsyncAnthropic, prompt: str, max_retries: int = 3) -> str:
    """
    调用 DeepSeek API（通过 Anthropic 兼容端点）生成论文精读报告。

    参数：
        client:     已初始化的 AsyncAnthropic 客户端实例
        prompt:     已构造好的完整 prompt 字符串（由 prompts.py 的 builder 函数生成）
        max_retries: 失败重试次数，默认 3 次

    返回：
        模型生成的 markdown 格式中文精读报告

    关键机制：
        1. thinking="enabled"  → 启用链式推理（CoT），模型会先"思考"再输出
        2. output_config.effort="max" → 控制思考深度为最大
        3. max_tokens=384000 → 最大输出长度，防止长报告被截断
        4. 失败指数退避重试：30s / 60s / 90s 逐次递增等待
    """
    for attempt in range(max_retries):
        try:
            # ── 核心 API 调用 ─────────────────────────────────────────
            # 使用流式 API（stream）而非 create()，因为非流式有 10 分钟超时限制
            # 论文翻译和分析任务通常需要 >10 分钟，必须用流式避免超时
            async with client.messages.stream(
                model=MODEL,                # 模型标识，如 deepseek-v4-pro[1m]
                max_tokens=384000,          # 最大输出 token 数（该模型上限为 384K）
                temperature=0.3,            # thinking 模式下 DeepSeek 会忽略此参数，但保留以兼容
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
            ) as stream:
                final_message = await stream.get_final_message()

            # ── 响应处理 ─────────────────────────────────────────────
            # final_message.content 是一个 ContentBlock 列表，包含两类 block：
            #   - type="thinking"  → 模型的内部推理过程（不可见文本，仅消耗 token）
            #   - type="text"      → 模型的实际输出（我们要的内容）
            # 这里只收集 text 块，跳过 thinking 块
            content_blocks = final_message.content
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


async def process_paper(
    txt_path: Path,
    start_delay: float = 0,
    include_translation: bool = False,
) -> None:
    """
    处理单篇论文的完整流程（异步协程）—— 两次 API 调用流水线。

    流程：
        1. 检查是否已有完整 .md 文件 → 有则跳过（断点续跑）
        2. 等待 start_delay 秒（错峰启动，避免 rate limit）
        3. 读取 .txt 文件 → 截断超长文本
        4. Call 1: 问题一（结构与翻译）→ 写入 .md（覆盖模式）
        5. 等待 INTER_CALL_DELAY 秒
        6. Call 2: 前置任务 + 问题二~五 → 追加到 .md（追加模式）

    参数：
        txt_path:           纯文本文件路径
        start_delay:        启动前等待秒数（用于实现错峰）
        include_translation: 是否在 Call 2 中输出英文翻译
    """
    paper_name = txt_path.stem
    md_path = OUTPUT_DIR / f"{paper_name}.md"

    # 断点续跑：已完整生成的跳过（含 "问题二" 标记 = 两次调用都完成）
    if _is_md_complete(md_path):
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
        # ── Call 1: 问题一（文章结构与翻译）──────────────────────────
        prompt1 = build_call1_prompt(paper_text)
        log(f"[{paper_name}] Call 1/2: 问题一 (structure & translation)...")
        try:
            result1 = await call_api(client, prompt1)
            log(f"[{paper_name}] Call 1 done ({len(result1)} chars)")

            with open(md_path, "w", encoding="utf-8") as f:
                f.write(result1)

        except asyncio.CancelledError:
            # 用户按 Ctrl+C → 协程被取消，向上传播
            # async with 的 __aexit__ 会自动关闭 httpx 连接，
            # 服务端检测到连接断开后会停止生成，实现停止计费
            log(f"[{paper_name}] Call 1 cancelled.")
            raise
        except Exception as e:
            log(f"[{paper_name}] Call 1 ERROR: {e}")
            error_path = OUTPUT_DIR / f"{paper_name}.error.txt"
            with open(error_path, "w") as f:
                f.write(f"Call 1 Error: {e}\n")
            return  # Call 1 失败则不再执行 Call 2

        # ── 调用间延迟 ──────────────────────────────────────────────
        await asyncio.sleep(INTER_CALL_DELAY)

        # ── Call 2: 前置任务 + 问题二~五（分析与评判）────────────────
        prompt2 = build_call2_prompt(paper_text, include_translation=include_translation)
        trans_status = "on" if include_translation else "off"
        log(f"[{paper_name}] Call 2/2: analysis (trans={trans_status})...")
        try:
            result2 = await call_api(client, prompt2)
            log(f"[{paper_name}] Call 2 done ({len(result2)} chars)")
            # 不同任务之间多空几行，视觉上易于分辨
            with open(md_path, "a", encoding="utf-8") as f:
                f.write("\n\n\n\n\n\n\n")
                f.write("\n\n---\n\n")
                f.write(result2)
            log(f"[{paper_name}] Saved to {md_path.name}")

        except asyncio.CancelledError:
            log(f"[{paper_name}] Call 2 cancelled.")
            raise
        except Exception as e:
            log(f"[{paper_name}] Call 2 ERROR: {e}")
            error_path = OUTPUT_DIR / f"{paper_name}.error.txt"
            with open(error_path, "w") as f:
                f.write(f"Call 2 Error (Call 1 succeeded): {e}\n")
            # .md 文件只包含 Call 1 的部分结果
            # _is_md_complete 检测到缺少 "问题二" 会跳过，下次运行会重新处理


async def main_async(include_translation: bool = False):
    """
    主异步入口：
        1. 扫描待处理的 .txt 文件
        2. 为每篇论文创建一个 asyncio Task，各 Task 错峰启动
        3. 通过 asyncio.gather 并发等待所有 Task 完成
        4. Ctrl+C 时优雅取消所有 Task

    参数：
        include_translation: 是否在 Call 2 中输出英文翻译
    """
    if not API_KEY:
        print("Error: ANTHROPIC_AUTH_TOKEN not set", flush=True)
        sys.exit(1)

    print(f"Using API: {BASE_URL}")
    print(f"Using model: {MODEL}")
    print(f"Stagger delay between calls: {STAGGER_DELAY}s")
    print(f"Inter-call delay: {INTER_CALL_DELAY}s")
    print(f"English translation: {'ON' if include_translation else 'OFF'}\n")

    # 扫描所有 .txt 文件
    txt_files = sorted(INPUT_DIR.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {INPUT_DIR}")
        sys.exit(1)

    # 过滤：跳过已完整生成 .md 的论文（断点续跑）
    files_to_process = []
    for f in txt_files:
        md_path = OUTPUT_DIR / f"{f.stem}.md"
        if _is_md_complete(md_path):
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
        task = asyncio.create_task(
            process_paper(txt_path, delay, include_translation=include_translation),
            name=txt_path.stem,
        )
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
    parser = argparse.ArgumentParser(
        description="Process academic papers using DeepSeek API (2-call pipeline)"
    )
    parser.add_argument(
        "--trans",
        action="store_true",
        default=False,
        help="Include English translations in the analysis output",
    )
    args = parser.parse_args()

    try:
        asyncio.run(main_async(include_translation=args.trans))
    except KeyboardInterrupt:
        print("\nScript terminated by user.", flush=True)


if __name__ == "__main__":
    main()
