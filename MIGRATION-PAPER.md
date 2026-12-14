# Somnium 论文发布面 · 迁徙清单

**生成**：2026-12-12 · **修订**：2026-12-14（v1.6 发布 + 发布面三处同步，见 §4.1）· **基线**：公开仓 `7f20eba` · **用途**：项目迁移时据此核对“论文相关的对外发布面”

> **先校准一个前提**：本项目**没有自建论文网站**（无 HTML 首页、无 GitHub Pages、无 docs 站点——已扫描确认，`has_pages=false`）。
> 论文的“网站”实际由三个**外部平台页面**构成：**Zenodo 记录页**（DOI 落地页）、**GitHub 仓库页 + Release 页**、以及 **DOI 解析服务**。
> 因此“迁移”的本质是：**带走可带走的东西（源码/PDF/元数据），并明确哪些外部坐标不可搬、只能保留或重建。**

---

## 1. 对外坐标总表（迁移前逐一核对）

### 1.1 Zenodo（DOI 注册方，**记录不可搬迁**）

| 角色 | DOI | 落地页 | 状态 |
|---|---|---|---|
| **概念 DOI**（始终指向最新版，引用用它） | `10.5281/zenodo.23278219` | → 跳转 **v1.6** | ✅ 200 |
| v1.0 | `10.5281/zenodo.23278220` | `/records/23278220` | ✅ |
| v1.1 | `10.5281/zenodo.23300996` | `/records/23300996` | ✅ |
| v1.2 | `10.5281/zenodo.23333007` | `/records/23333007` | ✅ |
| v1.3 | `10.5281/zenodo.23360320` | `/records/23360320` | ✅ |
| v1.4 | `10.5281/zenodo.23419489` | `/records/23419489` | ✅ |
| v1.5 | `10.5281/zenodo.23479114` | `/records/23479114` | ✅ |
| **v1.6（最新，2026-12-14 发布）** | `10.5281/zenodo.25179300` | `/records/25179300` | ✅ **概念 DOI 现指向此版** |

- 记录元数据：标题 *Somnium: A Recurrent World Model that Learns to Dream Before It Wakes*；作者 `Wang, Xiaoming(Will)`；许可 **CC BY 4.0**；`related_identifiers`: `isSupplementedBy → github.com/wilberforce1900/somnium`；无 community。
- **迁移含义**：DOI 归 Zenodo/CERN，**永久有效、不可转移所有权到别的平台**。换账号/换组织都不影响 DOI 解析；但**编辑记录需要原 Zenodo 账号**——迁移时务必保留该账号的访问权（这是唯一不可再生的凭证）。
- 已发布记录的文件修改政策（2026-12-12 官方文档核实）：发布后 **30 天内**可自助改文件；超期**仅限正当理由**（版权侵权/个人数据暴露），走 support；编辑草稿须在原发布后 **45 天内**发布；重新发布**不改 DOI**。
  → 迁移含义：v1.0–v1.5 六条记录**均已超出 30 天**，文件层已事实冻结；**v1.6（12-14 发布）在 30 天自助窗口内（约至 2027-01-13）**——其 PDF/源码包的首页 DOI 勘误（§4.1-a）在 git/Release 侧已完成，**Zenodo 侧须由记录所有者登录、在窗口内自助替换**，超期只能走 support 正当理由。

### 1.2 GitHub（代码 + PDF 分发，**可迁移**）

| 对象 | 坐标 | 状态 | 可迁移性 |
|---|---|---|---|
| 公开主仓 | `github.com/wilberforce1900/somnium` | public，未 archive，`7f20eba`，Homepage 指向概念 DOI | ✅ Transfer 或 mirror（README 里的相对链接不受影响） |
| Release | `v0.1-paper`（"Somnium paper v0.1 — preprint"） | 13 资产（下表；v1.6 两件于 2026-12-14 补入） | ✅ 随仓库 transfer 自动带走；mirror 需用 `gh release` 重建（标题与 notes 不在 git 里，须另行导出） |
| Release tag 指向 | `e21a019`（v1.5 DOI 修正版提交） | 落后 main 45 提交（不含 MCP/插件、ITER16–23、论文 v1.6） | 语义=“论文发布快照”，不建议重指；全量内容以 main 为准 |
| 仓库 topics | world-model / jepa / recurrent-neural-networks / dreaming / ai-research / pre-registration / pytorch | — | ✅ Transfer 保留 |
| 私有留档仓 | `wilberforce1900/somnium-private-archive` | private（历史重写前的旧对象） | 可选：不迁，或删除 |
| tabghach 组织 | `tabghach/somnium` | **不存在**（404） | — |

### 1.3 Release 资产（13 个，md5 可核验；v1.6 两件于 2026-12-14 补入）

| 资产 | 字节 | md5 |
|---|---|---|
| `somnium-paper.pdf`（v1.0） | 126,994 | `9d27fe9367adab02ce194113c809e6e5` |
| `somnium-paper-v1.1.pdf` | 165,902 | `39d1c0756dccedd5228af04ed23aaf9b` |
| `somnium-paper-v1.2.pdf` | 208,086 | `c5b32f04ca48c2171cc99b62868c155d` |
| `somnium-paper-v1.3.pdf` | 211,822 | `7024c9871870c2c231b8b06e341293eb` |
| `somnium-paper-v1.4.pdf` | 236,628 | `9c250da71677f25f42e3d8a9af99c9b3` |
| `somnium-paper-v1.5.pdf` | 245,331 | `93b95a2398b7ee37f7c52f2baea016e5` |
| `somnium-paper-v1.6.pdf` | 259,937 | `c62977f83a7a72b544961cbc37babc5a` |
| `somnium-paper-source-v1.1.tar.gz` | 75,245 | `1e23cc98286a83ddeb4dabcba279db21` |
| `somnium-paper-source-v1.2.tar.gz` | 96,130 | `882d7fc571684a625f1f70383eba9128` |
| `somnium-paper-source-v1.3.tar.gz` | 96,408 | `913a79598478a65051ee1b063bc09c83` |
| `somnium-paper-source-v1.4.tar.gz` | 105,711 | `a5c0e1ce41185158cf9f9dfe7136727d` |
| `somnium-paper-source-v1.5.tar.gz` | 107,823 | `5b6dd3f958dd7a99f5fe268a3dd56cb8` |
| `somnium-paper-source-v1.6.tar.gz` | 110,467 | `7d80e47c491c81221c1e9c4d05d3864a` |

**v1.6 两件的三个副本（2026-12-14 §4.1 修正后）**：

| 位置 | 状态 |
|---|---|
| git `paper/` | ✅ 修正后终版（上表 md5） |
| GitHub Release `v0.1-paper` | ✅ 与 git 逐字节一致（已下载回核） |
| Zenodo `25179300` | ⏳ **仍挂修正前的旧文件**：PDF 260,062 B `1200572f5a3b46c4a9b0235edb04b09d`、源码包 109,279 B `98a2c649bc919b14cb1e0444aeddf65c`（首页为 `(draft) · 概念 DOI · v1.5 DOI`）——待记录所有者在 30 天窗口内登录替换（§4.1-a） |

> 旧源码包（Zenodo 现挂）内文本为 **CRLF 行尾**（打包平台所致，非内容差异）；重建的新源码包与仓库同为 LF、逐字节一致，内容仅首页 DOI 行不同。
> v1.0 源码包 `paper/somnium-paper-source.tar.gz`（37,861 B，md5 `4f897abeef35e1e9a64f211677b64775`）**只在 git，不在 Release**。

> ⚠️ **v1.1 源码包是唯一不在 git 里的 Release 资产**（只在 GitHub Release 上）——迁移前务必 `gh release download` 备份，否则 mirror 时会丢。Release 的**标题与 notes 同样不在 git 里**（mirror 时须另行导出，见 §5.2）。

---

## 2. 仓库内的论文资产（迁移必带）

```
paper/
├── main.tex                      # LaTeX 主源（v1.6 终版；首页印自身版本 DOI 25179300）
├── refs.bib                      # 参考文献
├── figs/fig_scale.pdf            # 图 1 规模/剂量阶梯
├── figs/fig_norm.pdf             # 图 2 归一化治愈
├── figs/fig_overnight.pdf        # 图 3 两夜自驱
├── figs/fig_switch.pdf           # 图 4 维护度悬崖
├── make_figs.py / make_fig_norm.py / make_fig_switch.py   # 出图脚本（读 experiments/ 实测数据）
├── somnium-paper.pdf 及 v1.1–v1.6.pdf                  # 七版 PDF
├── somnium-paper-source*.tar.gz                          # 源码包（v1.2–v1.6 + v1.0）
├── ARXIV-SUBMISSION.md           # arXiv 投稿指南（当前停在 endorsement，未投）
└── arxiv-submission.tar.gz       # arXiv 投稿包（v1.0 内容，37,807 B）
```

配套文档（论文的“周边”，建议同迁）：

| 文件 | 作用 |
|---|---|
| `MODEL-CARD.md` | 模型卡（参数/已测边界/适用场景/引用） |
| `CLOSURE-CHECKLIST.md` | v1.5 结项清单（含复活触发器） |
| `FUTURE-WORK.md` | 路线图 P0–P5 + 算力预算（Aliyun/GCP 价格快照） |
| `ITER16-23-SUMMARY.md` | v1.5 之后的全部新结果总览（**= 论文 v1.6 的内容**，见 §4） |
| `results/registry.md` | 运行登记表（负结果照记，论文可审计性的核心） |
| `README.md` | 含 Cite-as、DOI 链、版本说明 |

**重编译**：`tectonic -X compile main.tex`（在 `paper/` 下；2026-12-14 复验 tectonic 0.17.0 可编译，14 页）。注意 `make_figs.py` 依赖仓库根的实验数据路径（用 `Path(__file__)` 相对定位，迁后仍可用）。

---

## 3. 规范引用（迁移后对外统一口径）

```bibtex
@misc{wang2026somnium,
  author = {Wang, Xiaoming (Will)},
  title  = {Somnium: A Recurrent World Model that Learns to Dream Before It Wakes},
  year   = {2026},
  doi    = {10.5281/zenodo.23278219},
  note   = {v1.6: 10.5281/zenodo.25179300 (latest); v1.5: 10.5281/zenodo.23479114; code: https://github.com/wilberforce1900/somnium}
}
```

**三个易错点（历史上都踩过）**：
1. `23278220` 是 **v1.0 版本 DOI**，不是概念 DOI——概念 DOI 是 `23278219`；
2. v1.1–v1.4 的 PDF **首页印的是 v1.0 的 DOI**；v1.5、v1.6 的 PDF **首页印各自的版本 DOI**（v1.6 的 git/Release 副本已修正，Zenodo 副本待替换，见 §4.1-a）——引用任一版本请用对应版本 DOI；
3. 代码许可是 **MIT**、论文是 **CC BY 4.0**，两者独立。

---

## 4. v1.5 之后的新成果（= 论文 v1.6 的内容）

公开仓在 v1.5 之后继续推进了 **ITER16–23**（2026-12-03 → 12-08，+8,352 行，22 提交），全部预登记、已判决、已入 `results/registry.md`，**并已于 2026-12-14 作为论文 v1.6 发布**（Zenodo `25179300`；仓库提交 `f8a9a62` 文档+`main.tex` 更新、`3aeed2a` 编译 PDF 与源码包、`7f20eba` 首页 DOI 勘误后重编译与重建）：

| 轴 | 迭代 | 判决 | 要点 |
|---|---|---|---|
| P0 开环分解 | P0 | 完成 | k=16 的 R² 差距 75.8% 发生在 k=2..16 滚动段 |
| P1 开环训练 | 16/16b | **Kill** | scheduled sampling 救 k=16（+37pp）但牺牲 k=1（−23pp），严格 Pareto 权衡 |
| P2 槽位记忆 | 17 | **Kill** | 学会线索选择性写入（0.41 vs 0.12），但长延迟召回仅 1.17×（门 2×，0/3） |
| P3/P5 网格外世界 | 18/18b/22/23 | **过（带边界）** | MiniGrid DoorKey-6x6/8x8、UnlockPickup：d_h≥256+1800cyc 通过；d_h 256→512 无增益；**条件性梦加速律**（~1.33×，仅当 wake 起步慢时出现） |
| P4 视觉世界 | 19/20/21 | 边界关闭 | 潜空间想象消除梦的负迁移（−8.33→+0.67pp）；k=1 追平 AR（−1.9pp）；k=8 仍落后（0.84 vs 0.93） |

**迁移时请确保带走**：`ITER16*`–`ITER23*-PLAN.md`（各含 §-R 判决）、`ITER16-23-SUMMARY.md`、`experiments/{openloop,memory,minigrid,visual}/`、`src/{memory,visual}.py`、`tests/test_iter16–19.py`、`paper/somnium-paper-v1.6.pdf`、`paper/somnium-paper-source-v1.6.tar.gz`。

### 4.1 v1.6 发布面的三处不同步（2026-12-14 批准修正；GitHub 侧已全部同步，仅剩 Zenodo 文件替换）

| # | 问题（修正前） | 修法 | 状态 |
|---|---|---|---|
| a | **PDF 首页未印 v1.6 版本 DOI**：首页为 `v1.6 preprint (draft) · Concept DOI 23278219 · v1.5 DOI 23479114` | 改 `main.tex` 第 30 行为 `v1.6 preprint · DOI: 10.5281/zenodo.25179300`，重编译、重建源码包 → 在 **30 天窗口内（约 2027-01-13 前）** Zenodo 自助替换 PDF+源码包（DOI 不变） | **git/Release ✅**（`7f20eba`）· **Zenodo ⏳** 待记录所有者登录替换 |
| b | **GitHub README 把 v1.5 标为 “latest version”**，并称 v1.6 为 “草稿” | 改 README 与 MODEL-CARD：v1.6 为已发布、latest = `25179300` | ✅ `d53781a` |
| c | **v1.6 资产未加入 GitHub Release `v0.1-paper`**（原 11 个资产，到 v1.5） | `gh release upload` 两资产 + 更新 release notes | ✅ 2026-12-14（13 资产，下载回核 md5 一致） |

- **a**：全文 14 页像素比对，仅第 1 页 DOI 行变化；新 PDF md5 `c62977f8…`、源码包 `7d80e47c…`（§1.3）。Zenodo 侧只能由记录所有者登录操作：`zenodo.org/records/25179300` → Edit → Files → 替换两文件 → Publish；DOI 不变；超期只能走 support。
- **b**：README 10 处 + MODEL-CARD 2 处——v1.6 标为已发布、latest=`25179300`、去 draft、当前状态段更新。
- **c**：两资产已上传；notes 头部改为 “v1.6 latest”、新增 v1.6 段、v1.5 段去 “final”。


---

## 5. 迁徙操作手册

### 5.1 如果迁到新 GitHub 账号/组织（推荐：Transfer，保留 star/watch/Release/issues）

```bash
gh api -X PATCH repos/wilberforce1900/somnium \
  -f new_owner='<new_owner>'          # GitHub 自动 301 重定向旧 URL
```
- Release 与资产随仓走；`homepage` 字段需手动确认仍为概念 DOI；
- 旧 URL `wilberforce1900/somnium` 会被 GitHub 永久重定向（但 Zenodo 记录里的 `isSupplementedBy` 建议更新为新地址）；
- **Zenodo 侧**：登录原账号 → Edit 各版本记录（至少最新的 v1.6）→ related identifiers 改新 URL（元数据随时可改，不影响 DOI）。

### 5.2 如果做 mirror（不 transfer）

```bash
git clone --mirror https://github.com/wilberforce1900/somnium.git
cd somnium.git && git push --mirror <new_remote>
# Release 资产不随 git 走——逐个重建：
gh release download v0.1-paper -R wilberforce1900/somnium -D ./release-assets   # 13 个，含唯一的 v1.1 源码包
gh release view v0.1-paper -R wilberforce1900/somnium --json body --jq .body > ./RELEASE-NOTES.md   # notes 不在 git 里
gh release create v0.1-paper -R <new_owner>/somnium --title "Somnium paper v0.1 — preprint" --notes-file ./RELEASE-NOTES.md ./release-assets/*
```

### 5.3 Zenodo 记录（任何方案都不迁）

- DOI 永久有效，**什么都不用做**；
- 仅在仓库地址变化后更新 `related_identifiers`；
- **保留原 Zenodo 账号访问权**（编辑记录的唯一途径）。

### 5.4 迁后核验清单

- [ ] `git ls-remote <new>` 的 main ≥ `7f20eba`（含 v1.6 终版 PDF 与源码包）
- [ ] Release 资产齐全（13 个，§1.3）；v1.6 PDF md5 = `c62977f8…`、源码包 `7d80e47c…`；v1.5 PDF `93b95a23…`、源码包 `5b6dd3f9…`；标题与 notes 已重建
- [ ] Zenodo `25179300` 的两文件 md5 = `c62977f8…` / `7d80e47c…`（§4.1-a 替换后；核对接口 `zenodo.org/api/records/25179300`）
- [ ] README 内相对链接（paper/、MODEL-CARD、FUTURE-WORK、mcp/、integrations/）无死链
- [ ] 概念 DOI `23278219` 解析到 **v1.6**（`25179300`）；v1.6 版本 DOI 直接可达
- [ ] 若迁了地址：Zenodo `isSupplementedBy` 已更新；本机 `~/somnium` 软链接与 `dsh/marketplace.json` source 已重指（已装 ZCode 插件依赖）
- [ ] 全对象隐私扫描仍为 0（历史已三遍净化，迁移不改变对象库）

---

## 6. 一句话总结

**最新版本**：论文 **v1.6**（2026-12-14，`10.5281/zenodo.25179300`；概念 DOI `23278219` 已指向它）。
**可迁**：仓库全部内容 + Release 资产 + 论文源码/PDF/元数据（带走 `paper/` 七版、配套文档、ITER16–23 计划与总结）。
**不可迁但不用迁**：8 个 Zenodo DOI（永久有效；只需保留原账号 + 迁后更新一处 URL）。
**最容易丢的**：v1.1 源码包（只在 Release 上）；Release 的标题与 notes（不在 git 里）。
**待办**：仅剩一项——Zenodo `25179300` 上的 PDF/源码包仍是修正前旧文件，须在 30 天窗口内（约 2027-01-13 前）由记录所有者登录替换（§4.1-a）；GitHub 侧三处已全部同步。
