## 项目用途

AI辅助半月报4篇论文精读。目标任务：  
**文章主要内容、核心创新点、收获与启发(引言分析、方法借鉴、思路拓展等)**

## 适用环境
Linux。Claude Code CLI下调用DS的API，需要按DS官网的教程配置环境变量（.bashrc里面export）

环境配置：
```bash
pip install -r requirements.txt
```

## 项目文件结构
请根据如下结构构建项目：
```
.
├── papers/                              # 这里面放待分析的 PDF 论文
│   ├── 1-s2.0-S2095927326002124-main.pdf
│   └── ...
├── output/
│   ├── original_texts/                  # extract_pdfs.py 提取的纯文本
│   ├── md_files/                        # process_papers.py 生成的最终中文报告
│   │   ├── 1-s2.0-S2095927326002124-main.md
│   │   └── ...
│   └── word_outputs/                    # Word 格式输出，粘到PPT里面好看一点
├── extract_pdfs.py                      # 一键提取 PDF → TXT
├── process_papers.py                    # 主流程：TXT → API → MD 报告
├── get_eng2word.py                       # 把英文提取到word里面，好截图粘到PPT里
├── CLAUDE.md
└── .gitignore
```

## 食用方法
1. 先将待分析的 PDF 论文放到 `papers/` 文件夹里。
2. 运行 `extract_pdfs.py`，会在 `output/original_texts/` 生成对应的纯文本（在CC上DS的api不支持读取图片，就没提取图片了）。
3. 运行 `process_papers.py`，读取纯文本，对于每一篇不同的论文，分别调用DS的API（间隔5秒），生成对应的MD文件保存在 `output/md_files/` 里（这一步会比较久）。
4. 运行 `get_eng2word.py`，仅将md文件中的英文提取到 `output/word_outputs/` ，使用12号times new roman，方便截图粘到PPT里。

### extract_pdfs.py
New feature added: skip PDFs that have already been extracted. 
### process_papers.py
- 功能：通过上步提取的txt文件生成解读后的md文件。

功能详述：
- 从环境变量中提取API_KEY和MODEL，发送api请求，若有多篇文献需要处理，则每篇文献的请求间隔5秒，避免触发rate limit。
- 会跳过已经生成了md文件的txt文件。
- 若在终端 Ctrl+C，会在服务器侧停止生成并停止计费。