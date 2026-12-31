# 排印两版论文

[中文 PDF](https://github.com/Astrix74/percuss/releases/download/v0.1.0/percuss-zh.pdf) · [English PDF](https://github.com/Astrix74/percuss/releases/download/v0.1.0/percuss-en.pdf) · [TRIPOD+AI 报告清单](tripod-ai.md)

两版是同一研究的技术报告，未经同行评审。文中的随包结果来自重做的嵌套交叉验证。用全部 314 人训练的最终权重尚无独立验证。

在仓库根目录运行以下命令。第一步只需要项目的开发依赖和可供 Matplotlib 使用的中文字体。
排版使用 Tectonic 0.17.0、Fandol、natbib 和 BibTeX，正文 PDF 留在 `runs/paper/`。
首次排版需要联网，由 Tectonic 从官方源缓存所需资源。以后可在两条排版命令中加 `-C` 离线运行。

```sh
uv run python -m checks paper
mkdir -p runs/paper
cd paper
tectonic --outdir ../runs/paper paper.zh.tex
tectonic --outdir ../runs/paper paper.en.tex
```

取数时写汇总文件名（去掉 .json）、逐层键名和小数位，例如 `\val{origin-network.methods.package.loss}{3}`。
只读 `docs/research/*.json`、`docs/numbers.json`、`study/results.json` 和 `study/bench-results.json`。
`\pct` 印百分数，`\points` 印不带百分号的百分点。`\ci` 和 `\cipoints` 取指定项的区间，键名是 `ci95` 或 `ci`。改动正文或汇总后重新生成，勿手改 `numbers.tex` 和图。
