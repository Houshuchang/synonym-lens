# -*- coding: utf-8 -*-
"""
SynonymLens 近义词透视镜 —— 语料数据构建脚本
数据源：NLTK Brown Corpus（15 种语域，约 116 万词）
输出：data.js（浏览器端可直接 <script> 加载，无需服务器）
运行：python build_data.py
"""
import json
import math
import os
import re
from collections import Counter, defaultdict

import nltk

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data.js")

# 语域中文名
CAT_ZH = {
    "adventure": "冒险小说", "belles_lettres": "文学随笔", "editorial": "社论",
    "fiction": "小说", "government": "政府文书", "hobbies": "兴趣爱好",
    "humor": "幽默", "learned": "学术论著", "lore": "民俗传说",
    "mystery": "侦探小说", "news": "新闻报道", "religion": "宗教文献",
    "reviews": "书评评论", "romance": "言情小说", "science_fiction": "科幻小说",
}

# 词组分主题、中文释义
SETS = [
    {"id": "important", "theme": "学术写作", "label": "重要的", "words": [
        ("important", "重要的（最通用的说法）"),
        ("significant", "重要的；有统计/学术意义的"),
        ("crucial", "至关重要的，决定性的"),
        ("vital", "生命攸关的；极其关键的"),
        ("essential", "必不可少的，本质的"),
    ]},
    {"id": "show", "theme": "学术写作", "label": "表明 / 展示", "words": [
        ("show", "显示，表明（最通用）"),
        ("demonstrate", "论证，演示（带有证明意味）"),
        ("reveal", "揭示（隐含此前不为人知）"),
        ("indicate", "表明，暗示（学术论文高频）"),
        ("illustrate", "举例说明，图解"),
    ]},
    {"id": "say", "theme": "学术写作", "label": "说 / 主张", "words": [
        ("say", "说（口语化、中性）"),
        ("claim", "声称，主张（常含争议）"),
        ("argue", "论证说，认为（学术高频）"),
        ("assert", "断言，坚称"),
        ("state", "陈述，声明（正式）"),
    ]},
    {"id": "think", "theme": "学术写作", "label": "认为 / 假定", "words": [
        ("think", "想，认为（最日常）"),
        ("believe", "相信，认为"),
        ("consider", "认为；考虑（较正式）"),
        ("assume", "假定，想当然地认为"),
        ("suppose", "猜想，假设"),
    ]},
    {"id": "use", "theme": "学术写作", "label": "使用 / 利用", "words": [
        ("use", "使用（通用）"),
        ("utilize", "利用（正式，常指有效利用）"),
        ("employ", "采用（方法/手段）；雇用"),
        ("apply", "应用，运用"),
        ("exploit", "充分利用；剥削"),
    ]},
    {"id": "change", "theme": "学术写作", "label": "改变", "words": [
        ("change", "改变（最通用）"),
        ("alter", "改动，改变（部分地改变）"),
        ("shift", "转移，转变（位置/方向/重心）"),
        ("modify", "修改，调整"),
        ("transform", "彻底改变，转变"),
    ]},
    {"id": "get", "theme": "学术写作", "label": "获得", "words": [
        ("get", "得到（口语通用）"),
        ("obtain", "获得（正式，学术高频）"),
        ("acquire", "习得，获取（经努力/逐渐获得）"),
        ("gain", "赢得，获得（益处/经验）"),
        ("receive", "收到（被动接收）"),
    ]},
    {"id": "help", "theme": "学术写作", "label": "帮助 / 促进", "words": [
        ("help", "帮助（通用）"),
        ("assist", "协助，辅助"),
        ("aid", "援助，帮助"),
        ("support", "支持（观点/人/物）"),
        ("facilitate", "促进，使便利（学术高频）"),
    ]},
    {"id": "start", "theme": "学术写作", "label": "开始 / 启动", "words": [
        ("start", "开始（通用）"),
        ("begin", "开始（较正式）"),
        ("commence", "开始（极正式，公告/仪式）"),
        ("initiate", "发起，启动（正式）"),
        ("launch", "发起，推出（项目/运动）"),
    ]},
    {"id": "show_significant", "theme": "通用辨析", "label": "大的", "words": [
        ("big", "大的（口语，具体）"),
        ("large", "大的，大规模的（正式）"),
        ("great", "巨大的；伟大的（抽象/评价）"),
        ("huge", "巨大的（强调，略带口语）"),
        ("enormous", "庞大的，极大的"),
    ]},
    {"id": "small", "theme": "通用辨析", "label": "小的", "words": [
        ("small", "小的（尺寸/数量）"),
        ("little", "小的（带感情色彩；口语）"),
        ("tiny", "微小的（强调极小）"),
        ("minor", "次要的，不严重的"),
        ("slight", "轻微的，微小的（程度）"),
    ]},
    {"id": "problem", "theme": "通用辨析", "label": "问题 / 困难", "words": [
        ("problem", "问题（最通用）"),
        ("issue", "议题；争议问题"),
        ("question", "疑问；要回答的问题"),
        ("difficulty", "困难（常用复数）"),
        ("trouble", "麻烦，困境"),
    ]},
    {"id": "difficult", "theme": "通用辨析", "label": "困难的", "words": [
        ("difficult", "困难的（正式中性）"),
        ("hard", "难的（口语通用）"),
        ("tough", "艰难的（口语，强调考验）"),
        ("complex", "复杂的（结构/系统）"),
        ("complicated", "复杂难懂的（带负面色彩）"),
    ]},
    {"id": "job", "theme": "通用辨析", "label": "工作 / 职业", "words": [
        ("job", "工作（可数，一份工作）"),
        ("work", "工作（不可数，体力/脑力劳动）"),
        ("career", "职业生涯，事业"),
        ("profession", "专门职业（律师/医生等）"),
        ("occupation", "职业（正式，表格式用语）"),
    ]},
    {"id": "look", "theme": "通用辨析", "label": "看", "words": [
        ("look", "看（最通用，强调视线方向）"),
        ("glance", "一瞥，快速看一眼"),
        ("gaze", "凝视，注视（长时间）"),
        ("stare", "盯着看（常含吃惊/无礼）"),
        ("peer", "眯着眼端详，费力地看"),
    ]},
    {"id": "beautiful", "theme": "通用辨析", "label": "美的", "words": [
        ("beautiful", "美丽的（最通用）"),
        ("pretty", "漂亮的（小巧、温柔）"),
        ("handsome", "英俊的（多指男性）"),
        ("gorgeous", "极美的（口语强调）"),
        ("attractive", "有吸引力的（中性正式）"),
    ]},
    {"id": "happy", "theme": "通用辨析", "label": "高兴的", "words": [
        ("happy", "高兴的，快乐的"),
        ("glad", "高兴的（一时之喜，常用be glad）"),
        ("pleased", "满意的，高兴的（较正式）"),
        ("delighted", "欣喜的，非常高兴的"),
        ("cheerful", "兴高采烈的（性格/氛围）"),
    ]},
    {"id": "fast", "theme": "通用辨析", "label": "快的", "words": [
        ("fast", "快的（描述运动速度）"),
        ("quick", "迅速的（强调耗时短）"),
        ("rapid", "快速的（正式，变化/增长）"),
        ("swift", "敏捷的，迅速的（书面）"),
        ("speedy", "快速的（多指程序/处理）"),
    ]},
    {"id": "old", "theme": "通用辨析", "label": "老的 / 古老的", "words": [
        ("old", "老的，旧的（最通用）"),
        ("ancient", "古代的，古老的"),
        ("elderly", "上了年纪的（礼貌说法）"),
        ("aged", "年迈的；陈年的"),
        ("antique", "古董的，古旧的"),
    ]},
    {"id": "answer", "theme": "通用辨析", "label": "回答 / 回应", "words": [
        ("answer", "回答（最通用）"),
        ("reply", "回复（较正式的回应）"),
        ("respond", "回应，作出反应（正式）"),
        ("react", "反应（本能/情绪上的）"),
    ]},
]

# 例句挑选时语域的优先顺序
CAT_PRIORITY = ["learned", "news", "editorial", "reviews", "government", "religion",
                "belles_lettres", "hobbies", "fiction", "adventure", "mystery",
                "humor", "lore", "romance", "science_fiction"]


def main():
    brown = nltk.corpus.brown
    cats = list(brown.categories())

    # 1) 按语域读取词序列与句子
    cat_tokens = {}          # cat -> [lower words]
    cat_sents = defaultdict(list)  # cat -> [[tokens]]
    n_tokens = Counter()
    for c in cats:
        words = list(brown.words(categories=c))
        cat_tokens[c] = words
        n_tokens[c] = len(words)

    total_tokens = sum(n_tokens.values())

    target_words = set()
    for s in SETS:
        for w, _ in s["words"]:
            target_words.add(w)

    # 2) 全语料词频（用于 PMI）
    all_counts = Counter()
    for c in cats:
        for w in cat_tokens[c]:
            all_counts[w.lower()] += 1

    # 3) 统计每个目标词
    words_data = {}
    for w in sorted(target_words):
        genre_counts = Counter()
        left = Counter()
        right = Counter()
        for c in cats:
            toks = cat_tokens[c]
            n = len(toks)
            for i, t in enumerate(toks):
                if t.lower() != w:
                    continue
                genre_counts[c] += 1
                if i > 0:
                    p = toks[i - 1].lower()
                    if p.isalpha():
                        left[p] += 1
                if i + 1 < n:
                    q = toks[i + 1].lower()
                    if q.isalpha():
                        right[q] += 1
        total = sum(genre_counts.values())
        min_count = 3 if total >= 100 else 2

        def top_colloc(counter):
            items = []
            for nb, cnt in counter.items():
                if cnt < min_count or nb == w:
                    continue
                if len(nb) < 2:
                    continue
                pmi = math.log2((cnt * total_tokens) / (total * all_counts[nb])) if total else 0
                items.append((nb, cnt, round(pmi, 2)))
            items.sort(key=lambda x: (-x[1], -x[2]))
            return items[:8]

        # 例句：每个语域最多取 1 句
        examples = []
        for c in CAT_PRIORITY:
            if len(examples) >= 3:
                break
            if genre_counts.get(c, 0) == 0:
                continue
            for sent in brown.sents(categories=c):
                low = [t.lower() for t in sent]
                if w in low and 6 <= len(sent) <= 38:
                    examples.append({"cat": c, "text": " ".join(sent).replace("``", '"').replace("''", '"')})
                    break

        words_data[w] = {
            "total": total,
            "per_million": round(total / total_tokens * 1e6, 1),
            "genre_counts": {c: genre_counts.get(c, 0) for c in cats},
            "genre_per_million": {c: round(genre_counts.get(c, 0) / n_tokens[c] * 1e6, 1) for c in cats},
            "left": top_colloc(left),
            "right": top_colloc(right),
            "examples": examples,
        }

    # 4) 组装输出
    words_out = {w: d for w, d in words_data.items()}
    sets_out = []
    for s in SETS:
        sets_out.append({
            "id": s["id"], "theme": s["theme"], "label": s["label"],
            "words": [w for w, _ in s["words"]],
        })
    gloss = {w: g for s in SETS for w, g in s["words"]}

    payload = {
        "meta": {
            "name": "SynonymLens 近义词透视镜",
            "corpus": "NLTK Brown Corpus（美国英语，1961 年出版）",
            "total_tokens": total_tokens,
            "categories": cats,
            "category_zh": CAT_ZH,
            "genre_size": {c: n_tokens[c] for c in cats},
            "gloss": gloss,
        },
        "sets": sets_out,
        "words": words_out,
    }
    js = "/* SynonymLens data - generated by build_data.py from NLTK Brown Corpus */\nwindow.SYNONYM_DATA = " + \
         json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(js)
    print("wrote", OUT, len(js), "chars")
    print("words:", len(words_out), "sets:", len(sets_out), "tokens:", total_tokens)
    for w in ["important", "significant", "facilitate", "commence"]:
        d = words_out[w]
        print(w, d["total"], d["per_million"], "left", d["left"][:3], "right", d["right"][:3], "ex", len(d["examples"]))


if __name__ == "__main__":
    main()