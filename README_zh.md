# research-skills

**面向机器学习与科研全流程的第一性原理 Agent Skills 套件**——让 AI 编程助手从“追指标打补丁的脚本生成器”，升级为懂立尺、懂证伪、懂学术规范的科研协作者。

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25158331.svg)](https://doi.org/10.5281/zenodo.25158331)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Skills: 9](https://img.shields.io/badge/Skills-9-2f6f4e.svg)](#技能清单)
[![Agent Compatible](https://img.shields.io/badge/Works%20With-Claude%20Code%20%7C%20Antigravity%20%7C%20Codex%20%7C%20Cursor-1f4e78.svg)](#快速开始)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](#工具自检)

[English](./README.md) | 简体中文

---

## 为什么做这套 Skills？

AI 助手跑实验、写论文很快，但也极易反复掉进同一批科研深坑：

| 高频 AI 科研翻车模式 | 对应技能 | 核心防线 |
|---|---|---|
| 为了“提点”不断加超参、阈值和 Loss 补丁，甚至一边改模型一边改评估脚本 | **[algo-taste](./algo-taste/SKILL.md)** | 零依赖 AST 审计脚本（`audit_iteration.py`），强制分离 `Challenge` 与 `Solution` 并计算补丁税账本 |
| 没做专业基础前验就开写：基线不对等、忽视物理量纲/因果与有效样本、把修数据 bug 吹成贡献、摘要充满 AI 不确定套话 | **[research-taste](./research-taste/SKILL.md)** | 4 分支按需路由：专业前验、零上下文平行常识审计（`parallel-commonsense-audit.md`）、两层领域词袋、零依赖 `check_manuscript.py` 机检门禁与中英文期刊路由 |
| 在架构上限里“修 A 坏 B / 按住葫芦浮起瓢”反复内耗 | **[iteration-taste](./iteration-taste/SKILL.md)** | 6 条普适研发铁律：第一性原理 Tradeoff、跷跷板停损、压缩比排序、验尺先于信尺、原始真值一跳锚定 |
| 文献综述引文不可溯源、靠记忆拼凑或遗漏关键工作 | **[literature-review](./literature-review/SKILL.md)** | 可复现多源检索漏斗（`litreview.py` 对接 OpenAlex/Crossref/Semantic Scholar）、主张台账（`claims.tsv`）与自动审计 |
| 跨稿二次舍入导致数字漂移、画图脚本硬编码误差棒、DOI 张冠李戴、标签泄漏带病投稿 | **[paper-revision-cycle](./paper-revision-cycle/SKILL.md)** | 改文字前先做代码—主张逐条核验、全精度数字与引文审核、分审稿人回复信与返修包组装 |
| 中文 `ctex` LaTeX 转 Word 惨不忍睹（三线表变无边线、交叉引用失效、`\zihao` 漏成明文） | **[latex-to-word](./latex-to-word/SKILL.md)** | 四阶段转换管线（`latex_to_docx.py`），输出可编辑 `.docx`、保留图/表/公式/文献交叉引用与三线表边框 |
| 理论证明跳步、数学科普缺图缺出处、PyTorch 训练显存/并行踩坑 | **[math-proof](./math-proof/SKILL.md)** · **[math-exposition](./math-exposition/SKILL.md)** · **[torch-model-design](./torch-model-design/SKILL.md)** | 11 类证明策略与模板、带校验链接的双语数学科普框架、PyTorch 2.x / FSDP2 / `torchao` 工程手册 |

> **v2.0 架构说明**：原状态机管理技能 `ai-research-manager` 已正式退役——只记进度表和状态标签无法阻止弱基线和补丁税。v2.0 改由更精简的 **`iteration-taste` → `algo-taste` + `research-taste`** 体系接管，用第一性原理与确定性代码审计替代形式主义流程表。

---

## 整体架构

所有技能遵循**渐进披露（Progressive Disclosure）**：常驻上下文只放极短元数据，触发后再读 `SKILL.md`，按需加载 `references/` 或执行 `scripts/`。

```mermaid
flowchart TD
    IT["iteration-taste<br/>6 条普适研发铁律 & 域路由"]

    IT --> AT["algo-taste<br/>ML 迭代反刷指标 & 补丁税<br/>+ AST audit_iteration.py"]
    IT --> RT["research-taste<br/>专业前验、科研论证与论文闭环<br/>（具体期刊临时配表，零硬编码）"]

    RT --> EN["references/en-sci.md<br/>英文 SCI 期刊路由"]
    RT --> ZH["references/zh-journal.md<br/>中文核心 / 业务期刊路由"]
    RT --> PCA["references/parallel-commonsense-audit.md<br/>零上下文平行常识审计"]
    RT --> MG["references/manuscript-gate.md<br/>两层领域词袋 + check_manuscript.py"]

    AT -.->|模型与系统| TMD["torch-model-design<br/>PyTorch 2.x / FSDP2 / 性能剖析"]
    AT -.->|理论证明| MP["math-proof<br/>ML 理论证明与收敛界"]
    MP -.->|概念科普| ME["math-exposition<br/>严谨中英数学讲解"]

    RT -.->|文献调研| LR["literature-review<br/>多库检索 + 证据台账 + litreview.py"]
    RT -.->|外审返修| PRC["paper-revision-cycle<br/>代码核验、逐条回复与投稿包"]
    ZH -.->|可编辑 Word| L2W["latex-to-word<br/>ctex → Word + 交叉引用 + 三线表"]
```

---

## 技能清单

| 技能 | 定位 | 关键脚本 / 参考 |
|---|---|---|
| **[iteration-taste](./iteration-taste/SKILL.md)** | 上层研发元协议与域路由器 | 6 条普适铁律、跷跷板停损、30 秒决策交接 |
| **[algo-taste](./algo-taste/SKILL.md)** | ML 与算法迭代品味（硬底线 vs 人罗盘） | [`audit_iteration.py`](./algo-taste/scripts/audit_iteration.py)（AST 补丁税与标尺隔离）、单元测试、3 份阶段手册 |
| **[research-taste](./research-taste/SKILL.md)** | 科研前验、平行常识审计与论文确定性门禁 | [`check_manuscript.py`](./research-taste/scripts/check_manuscript.py)（两层 YAML 词袋、1-hop JSON 对数、Word 浮动体序）、[`test_check_manuscript.py`](./research-taste/scripts/test_check_manuscript.py)、[`parallel-commonsense-audit.md`](./research-taste/references/parallel-commonsense-audit.md)、[`manuscript-gate.md`](./research-taste/references/manuscript-gate.md)、[`meteorology.yaml`](./research-taste/lexicons/meteorology.yaml)、[`en-sci.md`](./research-taste/references/en-sci.md)、[`zh-journal.md`](./research-taste/references/zh-journal.md) |
| **[literature-review](./literature-review/SKILL.md)** | 可复现、可审计的多源文献综述管线 | [`litreview.py`](./literature-review/scripts/litreview.py)（OpenAlex/Crossref/S2）、严格写作协议与证据审计 |
| **[paper-revision-cycle](./paper-revision-cycle/SKILL.md)** | 期刊外审返修全流程 | 代码—主张核验表、分审稿人回复信、投稿交付包检查 |
| **[latex-to-word](./latex-to-word/SKILL.md)** | 中文 `ctex` LaTeX → 可编辑 Word 管线 | [`latex_to_docx.py`](./latex-to-word/scripts/latex_to_docx.py)、SEQ/REF 后处理、OOXML 三线表、故障手册 |
| **[math-proof](./math-proof/SKILL.md)** | 顶会标准 ML 理论证明构建与校验 | 证明模板、扩散/流匹配理论、高阶概率工具 |
| **[math-exposition](./math-exposition/SKILL.md)** | 严谨双语数学概念与定理科普 | 文章骨架模板、权威配图与链接核验规范 |
| **[torch-model-design](./torch-model-design/SKILL.md)** | PyTorch 架构设计、分布式训练与推理优化 | 6 份深度参考（计算图、FSDP2、多模态时序、`torchao`） |

---

## 快速开始

全套技能采用工具无关的开放 Agent Skills 目录规范（`<skill-name>/SKILL.md` + YAML frontmatter）：

```bash
git clone https://github.com/guliqianxun/research-skills.git
```

将需要的技能文件夹复制到（或软链接到）你使用的 AI 工具目录：

| AI 工具 | 技能目录 |
|---|---|
| **Claude Code** | `~/.claude/skills/`（全局）或 `<项目>/.claude/skills/`（项目级） |
| **Antigravity / Gemini / OpenCode / Codex** | `~/.agents/skills/`（全局）或 `<项目>/.agents/skills/`（项目级） |
| **Cursor / Windsurf / Cline** | 复制进项目，在自定义规则中引用对应 `<skill>/SKILL.md` |

仓库根目录同时提供 [`.claude-plugin/marketplace.json`](./.claude-plugin/marketplace.json)，可直接作为插件包注册。

### 工具自检

```bash
# 运行 algo-taste AST 审计器单元测试（零第三方依赖）
python -m pytest algo-taste/scripts/test_audit_iteration.py

# 运行 research-taste 确定性论文门禁单元测试（零第三方依赖）
python research-taste/scripts/test_check_manuscript.py -v

# 审计你自己的 ML 仓库相对 main 的补丁税与标尺污染情况
python algo-taste/scripts/audit_iteration.py --repo /path/to/your/repo --base main

# 对论文主稿跑两层学科词袋 + 占位符 + Word 浮动体先后序机检
python research-taste/scripts/check_manuscript.py --manuscript path/to/main.tex --domain meteorology --check-float-order
```

---

## 如何引用

本仓库已通过 Zenodo 归档并分配永久 DOI：
- **全版本通用（Concept DOI，始终指向最新版）**：[`10.5281/zenodo.25158331`](https://doi.org/10.5281/zenodo.25158331)
- **`v2.0.0` 快照版本 DOI**：[`10.5281/zenodo.25158332`](https://doi.org/10.5281/zenodo.25158332)

GitHub 右侧边栏已根据 [**`CITATION.cff`**](./CITATION.cff) 自动生成 **"Cite this repository"** 一键复制 APA / BibTeX，也可直接复制下方 BibTeX：

```bibtex
@software{liu2026researchskills,
  author       = {Liu, Zhiheng},
  title        = {research-skills: First-Principles Agent Skills for Rigorous ML and Scientific Research},
  year         = {2026},
  version      = {2.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25158331},
  url          = {https://doi.org/10.5281/zenodo.25158331}
}
```

在项目 README 或论文致谢中引用：

```markdown
本项目科研工作流基于 [research-skills](https://github.com/guliqianxun/research-skills)（`iteration-taste`、`algo-taste`、`research-taste`）。
```

---

## 参与贡献与开源协议

欢迎提交 Issue 或 PR（详见 [CONTRIBUTING.md](./CONTRIBUTING.md)）。本项目基于 [MIT License](./LICENSE) 开源。
