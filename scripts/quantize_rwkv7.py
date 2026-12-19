#!/usr/bin/env python3
# 使用示例：在脚本所在目录运行，将 model.pth 换成原始 RWKV-7 G1 权重路径。
# 环境：Linux + NVIDIA GPU，先安装支持 CUDA 的 PyTorch，再安装其余依赖：
#   python -m pip install triton numpy gguf==0.19.0
#
# 默认生成 model.Q4_K.gguf；也可指定主干和输出头的位宽及输出路径：
#   python quantize_rwkv7.py model.pth
#   python quantize_rwkv7.py model.pth --bits 5 -o model.Q5_K.gguf
#   python quantize_rwkv7.py model.pth --bits 6 -o model.Q6_K.gguf
#
# Q4/Q5/Q6 使用 Q6_K 词嵌入，联合优化 emb + ln0 和 head + ln_out。
# --bits 16 或 8 从 PTH 直接导出 FP16 或 Q8_0，不做校准。
# 默认使用内置的 33 条独立校准文本，无需外部语料。已有输出文件不会被覆盖。
# 默认使用仓库内的 World 词表和聊天模板。
# 也可用 --vocab 指定本地词表。显存不足时可减小 --tile 和 --chunk：
#   python quantize_rwkv7.py model.pth --vocab ./rwkv_vocab_v20230424.txt --tile 1024 --chunk 2048 -o small_gpu.gguf

"""Quantize a BlinkDL RWKV-7 G1 .pth to GGUF on one NVIDIA GPU.

pip install torch triton numpy gguf==0.19.0
python quantize_rwkv7.py model.pth -o model.gguf
Default: Q4_K body and output, Q6_K embedding jointly fit with ln0;
24576 positions in 33 independent rows.
Use --preset base for the original single 8192-position calibration.
The repository supplies a local World vocabulary and chat template.
Use --calibration a.txt b.txt to replace the built-in multilingual/code samples.
No Albatross checkout, other GGUF, evaluation data or compiled extension needed.
"""

import argparse
import ast
import hashlib
import json
import mmap
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

VOCAB_SHA = "e6dee3d4e31b4d5c40ac99508ac6c701ceef4bed681bf2167ce9a908552bca89"
ROLES = ("att.receptance", "att.key", "att.value", "att.output", "ffn.key", "ffn.value")
INPUTS = ROLES[:3] + ("ffn.key",)
Q = gguf.GGMLQuantizationType

# Original texts: 8191 World tokens as one stream, plus a single initial 0.
CALIBRATION_TEXT = (
    """The last night train pulled in at 11:42. Mina carried a brown envelope with no address, just two words in pencil: East Gate. At the end of the platform the clock was running seven minutes slow. She had been here once before, in winter, when there was a bookshop next to the stairs.
"Did he leave a message?" she asked.
"No," the stationmaster said. "He left a key."
By morning a thin line of light had appeared beneath the door. The key was still warm. In her notebook she drew the shape of the corridor from memory and marked the three places where the brickwork had been repaired.

We estimate the response of a coupled system to a small change in the input. For each of the 24 stations, measurements were recorded at 10-minute intervals over a period of six months. After removing incomplete records, we retained 93.7% of the observations. The residuals exhibit a clear temporal pattern, even after controlling for the mean daily temperature. A comparison of the two panels in Fig. 3 suggests that the apparent improvement is due in part to changes in the sampling distribution. We therefore report results under both an independent split and a chronological split. All error bars indicate one standard deviation across five trials.

天刚亮，城南的旧桥还躲在雾里。李师傅把修好的收音机放在窗台上，慢慢转动旋钮。起初只有沙沙声，过了一会儿，一个清晰的声音在报时。今天是星期三，早上六点整。巷子口卖豆浆的人掀开了锅盖，白汽一直飘到二楼。
“您记得这台机器是什么时候买的吗？”
“记得。那年夏天，我第一次坐船去上海。回来时带了两件东西，一件是给你外婆的蓝布，一件就是它。”
小夏翻到说明书的最后一页，发现背面写着两行数字。它们看起来像电话号码，可是最前面为什么还有一个负号？

问题：两列火车从相距 420 千米的两地同时出发，相向而行。甲车每小时行驶 80 千米，乙车每小时行驶 60 千米，几小时后相遇？
解答：每经过一小时，它们之间的距离就缩短 80 + 60 = 140 千米。因此相遇的时间为 420 ÷ 140 = 3 小时。检验：甲车行驶了 240 千米，乙车行驶了 180 千米，两车的路程之和恰好是 420 千米。
补充说明：若甲车晚出发半小时，应先扣除乙车独自行驶的路程，再计算两车同时行驶的时间。

昨日の夕方、駅前の小さな図書館に寄った。返却期限を過ぎた本を窓口に出すと、係の人は笑って、次の予約は入っていませんよ、と言った。窓の外では雨が降り始めていた。私は傘を忘れたことに気づき、もう少しここで本を読むことにした。
서울의 작은 공원에는 오래된 지도가 걸려 있다. 지금은 넓은 도로가 지나가는 자리에 예전에는 물이 흘렀다고 한다. 우리는 지도를 따라 천천히 걸으며 사라진 다리의 흔적을 찾았다.

Le comité a publié vendredi un premier bilan de la saison. Malgré une hausse des dépenses, les recettes restent proches des prévisions. Les résultats détaillés seront disponibles à la fin du mois.
La carretera que une los dos pueblos se cerró a las ocho de la mañana. Según las autoridades locales, la circulación volverá a la normalidad antes del domingo.
Die Daten werden zunächst im Arbeitsspeicher abgelegt. Sobald die Verbindung wieder verfügbar ist, sendet das Gerät die fehlenden Nachrichten in der richtigen Reihenfolge.

В начале апреля на реке ещё лежал лёд. Мы вышли из дома рано утром и через час добрались до старой станции. В расписании было всего два поезда, и оба отправлялись после полудня.
في صباح اليوم التالي خرجنا من المدينة قبل شروق الشمس، وكان الطريق إلى القرية يمر بين الحقول. توقفنا عند الجسر الصغير لنسأل عن الطريق.
यह पुस्तक पहली बार दस वर्ष पहले प्रकाशित हुई थी। नए संस्करण में कई उदाहरण और अभ्यास जोड़े गए हैं।

Let $X_1,\\ldots,X_n$ be independent random variables with mean $\\mu$ and finite variance $\\sigma^2$. Define $S_n=\\sum_{i=1}^n X_i$. By independence,
\\[
  \\mathbb{E}[(S_n-n\\mu)^2] = \\sum_{i=1}^n \\operatorname{Var}(X_i) = n\\sigma^2.
\\]
Consequently, for any $\\epsilon>0$, Chebyshev's inequality gives
$\\Pr(|S_n/n-\\mu|\\ge\\epsilon)\\le \\sigma^2/(n\\epsilon^2)$.
The right-hand side converges to zero as $n\\to\\infty$, which proves the claim. Note that this argument does not require the variables to have identical distributions.

from collections import defaultdict
from pathlib import Path
import json
def read_events(folder: Path, limit: int = 1000):
    counts = defaultdict(int)
    for path in sorted(folder.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                event = json.loads(line)
                user = event.get("user_id")
                if user is None:
                    continue
                counts[user] += 1
                if len(counts) >= limit:
                    return dict(counts)
    return dict(counts)
if __name__ == "__main__":
    print(read_events(Path("data")))

#include <algorithm>
#include <cstdint>
#include <vector>
namespace indexer {
struct Range {
    std::uint64_t begin, end;
    bool empty() const { return begin >= end; }
};
std::vector<Range> merge(std::vector<Range> input) {
    std::sort(input.begin(), input.end(), [](const Range& a, const Range& b) {
        return a.begin < b.begin;
    });
    std::vector<Range> out;
    for (const auto& r : input) {
        if (r.empty()) continue;
        if (out.empty() || r.begin > out.back().end) {
            out.push_back(r);
        } else {
            out.back().end = std::max(out.back().end, r.end);
        }
    }
    return out;
}
} // namespace indexer

export async function loadRows(url, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("HTTP " + response.status);
  const { items = [], next = null } = await response.json();
  return {
    rows: items.map(({ id, title, tags }) => ({
      id, title: title.trim(), tags: tags ?? []
    })),
    next
  };
}
SELECT account_id, COUNT(*) AS n, SUM(amount) AS total
FROM payments WHERE status = 'paid' AND created_at >= '2025-01-01'
GROUP BY account_id HAVING COUNT(*) > 2 ORDER BY total DESC LIMIT 20;

# Storage format
Each page starts with a 32-byte header followed by a variable-length payload.
| Offset | Type | Description |
| ------ | ---- | ----------- |
| 0x00   | u32  | Magic number |
| 0x04   | u16  | Version |
| 0x06   | u16  | Flags |
Example configuration:
{"version":2,"name":"archive","enabled":true,"ports":[8080,8081],"limits":{"size":4096,"timeout":0.25}}
2025-06-02 09:41:35.037 INFO worker=3 read=8192 written=7168
2025-06-02 09:41:35.109 WARN worker=3 retry=1 delay_ms=500
"""
    + r"""
第七章　潮水
十月的最后一个星期天，县里的测绘队带着一箱玻璃底片上了岛。渡船靠岸时，海面平静，船头的缆绳却绷得笔直。水底有一道向北的急流，老周说，从前的船工都知道怎样借这道水过浅滩。我们顺着石阶往上走，在第三个平台看见一块铜牌，上面刻着“零点”。一个孩子蹲在旁边，用粉笔给石缝里的小螃蟹画了一座城。
午饭后，我们把底片放在白纸上，逐张对着窗户看。码头、盐田、小学的操场都认得出来，偏偏少了灯塔。队长抽出一张折了角的照片，指给我看远处一条细细的白线。我说那是浪，他没争辩，只让我沿着白线一直往右看。尽头有个黑点，放大了才发现，竟是两个人抬着一架梯子。原来，那年春天塔还没盖好，照片上留下的是岸边新刷的围墙。
傍晚，潮水漫过最下面的两级台阶。我们又去找那块铜牌。粉笔画已经模糊了，城门外多了一条小船，船上站着三个戴草帽的人。老周看了半天，忽然笑起来：“这孩子把咱们也画进去了。”

User: 能不能用厨房里的东西说明什么叫热容量？别用公式。
Assistant: 拿两只大小相同的杯子，一只装满水，另一只只装半杯。假如它们起初一样凉，想把水加热到同一温度，满杯就得多吸收一些热量。这里比较的是两杯水各自的热容量。
User: 那比热容呢？
Assistant: 这次固定质量，把水换成等重的食用油。要让它们都升高一度，水需要吸收更多热量。把比较的对象限定为单位质量，说的就是比热容。

【讀者來信】編輯您好，我在上期的路線圖上看到一條穿越山谷的虛線。請問這是尚未完工的步道，還是以前留下的產業道路？若帶小朋友同行，從哪個入口走比較合適？
編輯回覆：謝謝您提醒。圖例漏印了一項，虛線代表季節性開放的步道。北側入口有公車站和洗手間，沿途坡度較緩；南段有兩處陡坡，雨後容易打滑。出發前請向遊客中心確認開放情況。

Field notes, day 19 — one week after the move
By the time we unloaded the last crate, the shadow of the ridge had reached the orchard. The new shed had everything we had asked for except a level floor. A marble dropped at the door rolled all the way to the far corner and disappeared under a cabinet. This would not ordinarily have mattered, but the cabinet contained the balance we planned to use for every measurement that summer.
We could have raised the low end with a wedge. Instead, Jo suggested turning the instrument through half a circle and weighing the same sample again. If the error changed sign, we could cancel it by averaging the readings. If it did not, no amount of careful averaging would save the experiment. We tried it on a brass cylinder from the box marked STANDARDS, then on a handful of dry beans wrapped in paper. The cylinder weighed exactly the same both ways. The beans did not.
It took another hour to notice the draft. When the window above the desk was open, a thin strip of paper on the pan lifted at one edge. The difference was barely visible to the eye but easy to see in the last two digits of the display. We shut the window, reset the zero point, and began again. Somewhere under the cabinet the marble was still waiting.

Subject: Re: revised schedule for the northbound service
From: Mara Lee <mara@example.org>
To: Planning Group <planning@example.org>
Hi all,
> Will the 08:15 bus still meet the ferry on weekdays?
Yes, except on the first Monday in May, when the pier will be closed for inspection. I've attached a draft with the exceptions highlighted. Please check the footnotes on pp. 6–8 before we send this to print. In particular, “arrival” means the time the doors open, not the time the bus enters the terminal.
Thanks,
Mara

Abstract. A sparse sensor network can distinguish a moving source from a stationary source only if its clocks are sufficiently well synchronized. We study the case in which each clock has an unknown offset and a slowly varying drift. Rather than fitting an unrestricted trajectory, we model the path as a sequence of straight segments whose endpoints coincide with observed changes in direction. This choice reduces the number of free parameters but introduces a bias near sharp turns.
3.2 Sensitivity to missing observations
We reran the estimator after independently dropping each observation with probability p. At p = 0.2, the median localization error increased from 1.8 to 2.3 m (Table 2). Removing a contiguous interval of the same expected length had a larger effect, especially when the gap overlapped a turn. Results for the latter condition should be interpreted with caution: four of the twelve runs failed to converge within the allotted time and are omitted from the plot. The shaded regions represent the interquartile range, not confidence intervals.

\section{A discrete approximation}\label{sec:approx}
For a fixed step size $h>0$ and an initial value $y_0$, consider
\begin{align}
 y_{k+1} &= y_k + h f(t_k,y_k), & t_k &= kh, \\
 e_{k+1} &= e_k + h \bigl[f(t_k,y(t_k))-f(t_k,y_k)\bigr] + r_k .
\end{align}
Here $e_k=y(t_k)-y_k$. Suppose $|r_k|\le Mh^2/2$ and $f$ is Lipschitz in its second argument with constant $L>0$. Iteration of the inequality
$|e_{k+1}|\le(1+hL)|e_k|+Mh^2/2$ yields, for $kh\le T$ and $e_0=0$,
\[
  |e_k|\le \frac{Mh}{2L}\left((1+hL)^k-1\right)
         \le \frac{Mh}{2L}\left(\mathrm{e}^{LT}-1\right).
\]
The bound is uniform on the finite interval but deteriorates rapidly as $T$ increases.

例 4. 在 1 到 100 中等概率地抽取一个整数，已知它是偶数，求它能被 3 整除的概率。
解：满足已知条件的数一共有 50 个。既是偶数又能被 3 整除，就是 6 的倍数，依次为 6, 12, …, 96，共 16 个。因此所求条件概率为 16/50 = 8/25，而不是 1/3。
追问：把上界改成 102 呢？此时分母为 51，分子为 17，恰好等于三分之一。

User: I paid $84 after a 30% discount. How much was taken off?
Assistant: You paid 70% of the original price. Divide 84 by 0.70 to get $120, then subtract $84. The discount was $36.
User: What if the store had applied two successive 15% discounts instead?
Assistant: The second discount applies to the reduced price: $120 × 0.85 × 0.85 = $86.70. You would have paid $2.70 more.

//! A length-prefixed record reader. Trailing bytes belong to the next record.
use std::io::{self, Read};
const MAX_SIZE: usize = 1 << 20;
pub fn read_record<R: Read>(input: &mut R) -> io::Result<Vec<u8>> {
    let mut header = [0u8; 4];
    input.read_exact(&mut header)?;
    let n = u32::from_le_bytes(header) as usize;
    if n > MAX_SIZE {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "record too large"));
    }
    let mut data = vec![0; n];
    input.read_exact(&mut data)?;
    Ok(data)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_one() {
        let mut src = &b"\x03\0\0\0abc!"[..];
        assert_eq!(read_record(&mut src).unwrap(), b"abc");
        assert_eq!(src, b"!");
    }
}

package stream
import (
    "context"
    "time"
)
// Collect returns early if the producer closes the input channel.
func Collect(ctx context.Context, in <-chan int, delay time.Duration) ([]int, error) {
    timer := time.NewTimer(delay)
    defer timer.Stop()
    var buf []int
    for {
        select {
        case <-ctx.Done():
            return buf, ctx.Err()
        case v, ok := <-in:
            if !ok {
                return buf, nil
            }
            buf = append(buf, v)
        case <-timer.C:
            return buf, nil
        }
    }
}

#include <cuda_runtime.h>
template<int BLOCK>
__global__ void row_sum(const float* __restrict__ x,
                        float* __restrict__ out, int cols) {
    __shared__ float partial[BLOCK];
    const int tid = threadIdx.x;
    const float* row = x + blockIdx.x * cols;
    float acc = 0.0f;
    for (int i = tid; i < cols; i += BLOCK)
        acc += row[i];
    partial[tid] = acc;
    __syncthreads();
    for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = partial[0];
}
// Launch one block per row with a power-of-two block size.
void reduce_rows(const float* x, float* y, int rows, int n, cudaStream_t s) {
    if (rows > 0) row_sum<256><<<rows, 256, 0, s>>>(x, y, n);
}

# 可变长度序列按长度降序排列，返回逆置换以恢复原顺序。
import torch
from torch.nn.utils.rnn import pad_sequence
def collate(batch: list[torch.Tensor], pad_id: int = 0):
    lens = torch.tensor([t.size(0) for t in batch])
    lengths, order = lens.sort(descending=True)
    padded = pad_sequence([batch[i] for i in order.tolist()],
                          batch_first=True, padding_value=pad_id)
    mask = torch.arange(padded.size(1))[None, :] < lengths[:, None]
    return padded, mask, order.argsort()
def test_collate():
    data = [torch.tensor([7]), torch.tensor([5, 0, 9])]
    x, mask, inv = collate(data)
    assert x[inv].tolist() == [[7, 0, 0], [5, 0, 9]]
    assert mask.sum(dim=1).tolist() == [3, 1]

diff --git a/lib/paths.py b/lib/paths.py
index 4d82b3f..71a02ed 100644
--- a/lib/paths.py
+++ b/lib/paths.py
@@ -18,4 +18,6 @@ def parse_path(value):
-    name, ext = value.split(".")
+    name, sep, ext = value.rpartition(".")
+    if not sep or not name:
+        return value, ""
     if not ext:
         raise ValueError("empty extension")
     return name, ext.lower()
$ python -m pytest -q tests/test_paths.py
....F..                                                         [100%]
E   AssertionError: assert ('a', 'gz') == ('a.tar', 'gz')
1 failed, 6 passed in 0.08s
Review: the test ran against an older wheel. After reinstalling the local package in editable mode, all seven cases passed.

<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Reading list</title>
<style>
  main { display: grid; gap: 1rem; grid-template-columns: 2fr 1fr; }
  li[data-read="yes"] a { color: #536471; text-decoration: line-through; }
  @media (max-width: 640px) { main { grid-template-columns: 1fr; } }
</style></head>
<body><main>
  <ol id="books"><li data-read="yes"><a href="/book/42">Wind &amp; Water</a></li></ol>
  <aside aria-label="Filters"><label><input type="checkbox" id="hide"> Hide read books</label></aside>
</main>
<script>
document.querySelector("#hide").addEventListener("change", event => {
  for (const item of document.querySelectorAll("li[data-read=yes]")) {
    item.hidden = event.target.checked;
  }
});
</script></body></html>

WITH daily AS (
    SELECT site, CAST(ts AS DATE) AS day, AVG(value) AS mean_value
    FROM readings
    WHERE quality = 'ok' AND value IS NOT NULL
    GROUP BY site, CAST(ts AS DATE)
)
SELECT site, day, ROUND(mean_value, 3) AS avg_today,
       LAG(mean_value) OVER (PARTITION BY site ORDER BY day) AS prev
FROM daily ORDER BY site, day;
site,day,avg_today,prev
A-07,2026-01-29,-0.032,
A-07,2026-01-30,0.105,-0.032
A-07,2026-01-31,0.094,0.105
B-11,2026-02-01,12.580,
B-11,2026-02-03,13.002,12.580

#!/usr/bin/env bash
set -euo pipefail
for file in "$@"; do
    [[ -f "$file" ]] || continue
    awk -F ',' 'NR>1 && $3!="" {n++; s+=$3} END {if(n) printf "%.4f\n", s/n}' "$file"
done
# build.yaml
name: checks
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
      - run: cmake --build build -j 4
      - run: ctest --test-dir build --output-on-failure

GET /v2/search?q=ice%20cream&lang=fr&page=2 HTTP/1.1
Host: catalog.example.org
Accept: application/json
If-None-Match: "bc3d719e"
HTTP/1.1 200 OK
Content-Type: application/json; charset=utf-8
Cache-Control: max-age=60
{
  "request_id": "aa918d24-7e54-447e-a032-d4b04d35e620",
  "results": [
    {"id": 101, "title": "Glace à la vanille", "price": 3.95, "tags": ["été", "froid"]},
    {"id": 116, "title": "Sorbet citron", "price": 4.20, "note": "Servi dans un verre de 12\""}
  ],
  "next": null,
  "cached": false
}

金曜日の午後、商店街の会議室で夏祭りの打ち合わせがありました。去年は会場の入り口に屋台が集中し、ベビーカーを押して通るのが難しかったそうです。今年は通りの両側に少しずつ間隔を空けて並べることにしました。
「雨が降ったら、演奏会はどうしますか」
「小学校の体育館を借りる予定です。朝七時までに決めて、町内放送でお知らせします」
帰り道、角のパン屋さんが焼きたてのあんパンを一つくれました。袋にはもう、花火の絵が印刷されていました。

전시 안내 | 사진으로 보는 도시의 변화
같은 장소에서 찍은 두 장의 사진을 나란히 놓았습니다. 왼쪽은 1978년 봄, 오른쪽은 지난달의 모습입니다. 건물의 높이와 간판은 달라졌지만 길이 휘어지는 모양은 그대로입니다. 사진 아래에 있는 버튼을 누르면 이 동네에서 어린 시절을 보낸 주민들의 이야기를 들을 수 있습니다.

Почему одни и те же слова в разных словарях стоят в разном порядке? Дело в том, что составители выбирают разные принципы расположения материала. В орфографическом словаре удобно искать слово по первым буквам. В тематическом словаре рядом окажутся названия предметов, связанных с одной областью жизни. Например, к слову «кухня» можно подобрать «чайник», «плита» и «посуда». Выбор зависит от того, какую задачу решает читатель.

La primera vez que hice pan seguí la receta al pie de la letra: 500 g de harina, 325 ml de agua, diez gramos de sal y un poco de levadura. Al cabo de dos horas la masa apenas había crecido. Mi abuela miró el termómetro de la cocina y me preguntó si yo también tendría ganas de levantarme con tanto frío. Desde entonces dejo el cuenco junto a la ventana por la que entra el sol.
—¿Y cómo sabes que ya está listo?
—Presiona la superficie con un dedo. Si la marca desaparece despacio, es hora de encender el horno.

Au troisième étage, la salle de lecture donne sur les toits. On y trouve une collection de cartes anciennes dont certaines portent, dans la marge, des annotations à l'encre rouge. « Ce sont les corrections des marins », explique la conservatrice. Pour les rendre visibles sans abîmer le papier, son équipe a photographié chaque feuille sous plusieurs angles. Les images seront mises en ligne au printemps prochain.
Wer mit dem Fahrrad anreist, kann es kostenlos im Innenhof abstellen. Der Zugang erfolgt über die schmale Gasse hinter dem Museum. Bitte beachten Sie, dass die Eingangstür nach 18 Uhr nur von innen geöffnet werden kann.
Para acompanhar o pedido, informe o número que aparece no comprovante de pagamento. O prazo é contado em dias úteis a partir da confirmação. Caso o endereço esteja incorreto, entre em contato com a loja antes do envio.

في المساء جلست ليلى قرب النافذة تقرأ الرسالة للمرة الثانية. كانت جدتها تصف بيتًا صغيرًا له باب أزرق وشجرة ليمون في وسط الفناء. لم تجد ليلى اسم الشارع في الخريطة الجديدة، لكن سائق الحافلة تذكر المخبز القديم وأشار إلى الطريق المؤدي إلى البحر.
س: متى تفتح المكتبة أبوابها يوم السبت؟
ج: من الساعة التاسعة صباحًا حتى الثانية بعد الظهر، ولا حاجة إلى حجز مسبق.

आज स्कूल में बच्चों ने बारिश का पानी मापने के लिए एक प्रयोग किया। उन्होंने एक खाली बोतल को काटकर उसमें पैमाना लगाया और उसे खुली जगह पर रख दिया। अगले दिन सुबह सबने अपनी कॉपी में पानी की ऊँचाई लिखी। महीने के अंत में वे इन आँकड़ों की मदद से एक ग्राफ बनाएँगे।

เช้าวันนี้ตลาดริมแม่น้ำคึกคักกว่าทุกวัน แม่ค้ากำลังจัดผลไม้ใส่ตะกร้า ส่วนเด็ก ๆ ช่วยกันเขียนป้ายราคา เราซื้อมะม่วงสองกิโลแล้วเดินกลับบ้าน
Khi trời bắt đầu mưa, chúng tôi ghé vào một quán nhỏ bên đường. Chủ quán mang ra hai tách trà nóng và chỉ cho chúng tôi xem những bức ảnh cũ của thành phố.
Bu sabah vapur iskelesinde uzun bir kuyruk vardı. Görevli, sis yüzünden ilk iki seferin iptal edildiğini, bir sonraki vapurun saat onda kalkacağını söyledi.

区间观测记录（续）
站点	时刻	水位/cm	备注
东港	05:40	−12.5	低潮，露出礁石
东港	08:10	+36.0	有小浪
东港	11:25	+98.5	接近高潮
注：水位以石阶旁的铜牌为基准。负值表示海面低于基准面，并非仪器故障。抄录时保留一位小数，缺测项用“—”表示，不要填零。
小夏把记录放到那本旧说明书旁边。原来背面写的不是电话号码，而是外公第一次出海时记下的两组潮位。她找来一支铅笔，在数字旁边轻轻补上了单位。

Appendix B. Reconstructing the timetable
The station clock showed 11:35 when the last train arrived. Mina checked the printed ticket: the scheduled arrival was 11:42, exactly seven minutes later. The watch in the lost-property drawer agreed with the ticket. For the first time that night she wondered whether the clock had been set back on purpose.
She walked down the corridor, counting the patches of new brickwork. At the third patch she held the envelope up to the light. Under the words East Gate, almost hidden by the crease, was the faint impression of a number. She shaded it with the side of her pencil. It was not a date or a platform number. It was the number stamped on the little brass key.
“Where did you say he went?”
The stationmaster folded his newspaper. “I didn't. But if you're going after him, you'd better take the stairs. The lift hasn't worked since January.”

User: Summarize the discrepancy in one sentence, then give the two times in 24-hour format.
Assistant: The platform clock was seven minutes slow when the train arrived.
{"displayed":"23:35","actual":"23:42","offset_minutes":-7}

校对记录：有人把“慢七分钟”理解成火车晚点七分钟。两者不是一回事。已知站台上的钟偏慢，读数加七分钟才是实际到站时间。若要判断列车有没有晚点，还得比较实际到站时间和时刻表上的时间。这一趟恰好正点。

The next morning the stationmaster opened the case with a small brass key, moved the minute hand forward seven marks and closed the glass door. For the rest of the day, passengers arriving early for their trains were surprised to find the station clock telling the right time.
"""
)


# Independent original documents. Each has exactly 511 World tokens before BOS.
ARTICLES = (
    r"""On the last Thursday in March a woman came into my father's shop with a violin case under one arm and a paper bag full of spoons under the other. She put the spoons on the counter first. They made a sound like a small crowd applauding at the end of a long speech.

"Do you buy silver?"

My father took off his glasses and held one of the spoons up to the window. I could see a dent in the bowl and, just above his thumb, the outline of a ship.

"Only if you can tell me where it came from."

"From a drawer," she said, quite seriously. "The second one down."

I was fourteen that spring, old enough to know when to make myself scarce. I went through to the back room and turned on the radio. The man who read the shipping forecast was halfway through a list of places where it would rain tomorrow. By the time he reached the islands I could hear someone playing a scale.

I had never heard my father play. There was a photograph of him in the hall, standing with a group of boys in dark jackets on the steps of the town hall, each holding an instrument. I had always assumed he'd borrowed his for the occasion.

The scale stopped. Then came the first four notes of a tune I knew, followed by a pause, a soft curse and the same four notes again. I pushed the door open with my foot.

"Ah," said the woman. "You have an audience."

My father looked at me over the top of his glasses. He had put them back on upside down. He handed me the bow.

"Your turn."

Years later, when we were clearing out the shop, my sister asked me what had become of the violin. I told her the truth: the woman had taken it home on the bus, along with every spoon except the one with the ship on it.

"And where's that one?"

I knew exactly where it was. Every morning for as long as I could remember, my father had used it to measure the tea. I pulled out the second drawer and there it lay, the little ship sailing steadily towards the handle.

My sister held it to the light. "That's odd," she said. "Look at the sail."

The dent I remembered was still there. What I had taken for a patch of tarnish was a small engraved date, and the date was my birthday.""",
    r"""港口旧址考察记

旧海关大楼是一座三层砖木建筑，正门朝西，门楣上刻着一八九六年的字样。若从今天的街道看过去，很难理解当初为什么要把最漂亮的一面留给一堵仓库的后墙。直到我们在档案馆找到那张手绘的航道图，才发现脚下这条街在一百年前还是河床。

“你把图倒过来试试。”馆员递给我一把放大镜，“那时候画船图的人习惯把上游放在上面。”

图纸右下角密密麻麻写着十几行小字，其中有一句提到，因新码头尚未竣工，旅客须在浮桥换乘小艇。同行的建筑师用铅笔在透明纸上描出浮桥的轮廓，又把它叠到一张现代测绘图上。桥的另一头恰好落在市立剧院的售票处。

La antigua aduana, construida a finales del siglo XIX, conserva una escalera de madera que comunica las oficinas con la galería del primer piso. En la pared norte todavía pueden verse las marcas de dos inundaciones. La más alta, fechada en noviembre de 1911, se encuentra a casi dos metros del suelo.

El edificio dejó de funcionar como aduana en 1936 y durante varias décadas sirvió de almacén. Las obras de restauración comenzaron en 1987. Al retirar el revestimiento de la fachada, los trabajadores descubrieron una serie de números pintados en azul sobre los ladrillos. Según los planos de la época, indicaban el nivel del agua en centímetros.

如今站在二楼的长廊上，能看到一排梧桐树和来往的电车。只有下过大雨，路面的积水才会倒映出拱门的影子。
那时候，船就停在二楼的窗户正下面。""",
    r"""# 最小二乘迭代的收敛速度

设 $A\in\mathbb{R}^{m\times n}$ 列满秩，$b\in\mathbb{R}^m$。考虑无约束问题
\[
 \min_x F(x)=\tfrac12\|Ax-b\|_2^2.
\]
记 $H=A^\top A$ 的最小、最大特征值分别为 $\mu,L$。

**命题**　若 $0<\eta<2/L$，则从任意初值出发，迭代
$$x_{k+1}=x_k-\eta A^\top(Ax_k-b)$$
均收敛到唯一极小点 $x_*$。

**证明**　由正规方程 $A^\top(Ax_*-b)=0$，误差 $e_k=x_k-x_*$ 满足 $e_{k+1}=(I-\eta H)e_k$。矩阵 $H$ 实对称，可取一组标准正交特征向量作为基。沿特征值 $\lambda$ 对应的方向，每一步将误差分量乘以 $1-\eta\lambda$，故
\[
 \|e_k\|_2\le\max\{|1-\eta\mu|,|1-\eta L|\}^k\|e_0\|_2.
\]
两端的绝对值均小于一，命题得证。

当初始误差沿收缩最慢的特征方向时，上界取等号。令两个端点的收缩因子绝对值相等，得到最优固定步长 $\eta=2/(L+\mu)$。若 $\mu=1,L=9$，则步长为 0.2，两个方向的误差分别乘以 0.8 和 −0.8。前者保持符号，后者逐步交替；两者的渐近收敛因子均为 $(L-\mu)/(L+\mu)$。注意，范数收敛并不要求误差逐分量单调。""",
    r"""Variación estacional del ruido subacuático en un lago somero

Resumen. Durante dos inviernos consecutivos registramos el sonido en seis puntos situados a distintas profundidades. Tras ajustar por la velocidad del viento, la mediana de la potencia en la banda de 80 a 250 Hz disminuyó 6,4 dB al formarse la capa de hielo. Los impulsos de alta frecuencia fueron más frecuentes en las dos horas posteriores a la puesta del sol. Su aparición guardó mayor relación con la rapidez del enfriamiento que con la temperatura mínima diaria.

Métodos. Los equipos grabaron a 48 kHz con una resolución de 24 bits. Se corrigió la deriva de cada reloj por interpolación lineal entre dos pulsos de sincronización. En el segundo invierno se excluyeron las estaciones S2 y S5 por filtraciones de agua. Dividimos la señal en intervalos disjuntos de 30 s y estimamos la densidad espectral de potencia mediante ventanas de Hann de 4096 muestras con un solapamiento del 50 %.

El modelo mixto incluyó un intercepto aleatorio por estación y efectos fijos del viento, la hora y la presencia de hielo. Para conservar la dependencia temporal, en las 2000 réplicas de remuestreo se seleccionaron días completos y no intervalos aislados.

Resultados. En la estación menos profunda, un pico próximo a 120 Hz desapareció al apagar una bomba del puerto. La exclusión de esa banda redujo la diferencia estimada en 0,3 dB sin alterar su signo.

Discusión. Un aumento del alcance de propagación al anochecer podría explicar el máximo observado sin que aumentara el número de fracturas. Una red de receptores sincronizados permitiría localizar cada evento a partir de las diferencias entre los tiempos de llegada.

Figura 3a. Espectrogramas antes y después de la congelación del lago. Las zonas blancas indican intervalos sin datos. Ambos paneles utilizan la misma escala de color.""",
    r"""Residents on both sides of the border will be able to use the same ticket on local trains from Monday, following a two-year trial that attracted nearly 40,000 passengers.

The new pass, which costs €29 a month for adults and €14.50 for students, covers services at 37 stations. It cannot be used on international express trains. Passengers who already hold an annual ticket can apply for a partial refund online or at a staffed station.

"It's the first time I've been able to get all the way to work without queuing at the ticket office twice," said Léa Martin, a pastry chef who travels across the river six days a week. "But the last train back still leaves before the end of my shift on Saturdays."

The regional transport authority said it was in talks with both operators about extending the timetable. A decision is expected in September.

À partir de lundi, les distributeurs automatiques proposeront le nouvel abonnement dans les deux langues. Pour les voyageurs qui ne disposent pas d'un téléphone compatible, une carte rechargeable sera disponible aux guichets. La première carte est gratuite. En cas de perte, son remplacement sera facturé cinq euros.

Les associations d'usagers demandent également un renforcement du service le dimanche et une meilleure coordination avec les autocars interurbains. Selon la présidente du comité local, certaines correspondances ne laissent que trois minutes pour changer de quai.

利用者の声
「朝の通勤が楽になるのはありがたいですが、駅までのバスが少ないので、結局車を使うことになりそうです」と、郊外に住む会社員は話している。鉄道会社によると、来月から主要な駅で自転車を預けることができるようになるという。

運行情報（平日）
中央駅発　06:12、06:42、07:02、07:22、07:42
空港行きの始発列車は３番線から発車します。工事期間中は西口のエレベーターが使えません。大きな荷物をお持ちの方は東口をご利用ください。
お問い合わせ：案内所（年中無休）""",
    r"""#include <cassert>
#include <cstddef>
#include <limits>
#include <optional>
#include <string_view>

namespace wire {
// 长度字段以十进制 ASCII 编码，冒号后面紧跟原始数据。
// 返回的视图引用输入缓冲区，调用方需要保证其生命周期。
struct Frame {
    std::string_view payload;
    std::size_t consumed;
};

std::optional<Frame> parse_frame(std::string_view input) noexcept {
    using size_type = std::size_t;
    constexpr auto limit = std::numeric_limits<size_type>::max();
    size_type size = 0;
    size_type pos = 0;

    while (pos < input.size() && input[pos] != ':') {
        const char ch = input[pos++];
        if (ch < '0' || ch > '9') {
            return std::nullopt;
        }
        const auto digit = static_cast<size_type>(ch - '0');
        // 先检查再乘，避免无符号整数回绕。
        if (size > (limit - digit) / 10) return std::nullopt;
        size = size * 10 + digit;
    }
    if (pos == 0 || pos == input.size()) return std::nullopt;
    ++pos;
    if (size > input.size() - pos) return std::nullopt;
    return Frame{input.substr(pos, size), pos + size};
}
}  // namespace wire

int main() {
    using namespace std::literals;
    constexpr auto input = "3:a\0b0:"sv;
    auto first = wire::parse_frame(input);
    assert(first && first->payload == "a\0b"sv);
    auto second = wire::parse_frame(input.substr(first->consumed));
    assert(second && second->payload.empty());
    assert(!wire::parse_frame("4:abc"));
    assert(!wire::parse_frame("-1:x"));
    assert(!wire::parse_frame("12"));
    assert(!wire::parse_frame(":bad"));
    return 0; // all passed
}""",
    r"""// router.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';

// 같은 키가 여러 번 나타나면 마지막 값만 남기지 않고 순서를 보존한다.
export function readQuery(input) {
  const params = new URL(input, 'https://example.org/').searchParams;
  const fields = new Map();
  for (const [name, value] of params) {
    const list = fields.get(name) ?? [];
    list.push(value);
    fields.set(name, list);
  }
  return fields;
}

export function pageNumber(fields, fallback = 1) {
  const [raw] = fields.get('page') ?? [];
  if (!raw || !/^[1-9]\d*$/.test(raw)) return fallback;
  const n = Number(raw);
  return Number.isSafeInteger(n) ? n : fallback;
}

test('repeated keys, UTF-8 and fragments', () => {
  const fields = readQuery('/search?tag=c%2B%2B&tag=서울&q=a+b#results');
  assert.deepEqual(fields.get('tag'), ['c++', '서울']);
  assert.equal(fields.get('q')[0], 'a b');
  assert.equal(pageNumber(fields), 1);
});

test('names inherited from Object.prototype are ordinary keys', () => {
  const data = readQuery('?constructor=x&toString=ok&__proto__=');
  assert.equal(data.size, 3);
  assert.deepEqual(data.get('__proto__'), ['']);
});

test('pagination accepts positive decimal integers only', () => {
  for (const raw of ['0', '-2', '1.5', '1e3', '', '999999999999999999']) {
    const args = readQuery('?page=' + encodeURIComponent(raw));
    assert.equal(pageNumber(args, 7), 7);
  }
  assert.equal(pageNumber(readQuery('?page=42&page=2')), 42);
});

test('empty', () => {
  assert.equal(readQuery('/').size, 0);
});""",
    r"""## Streaming summaries with bounded memory

Use `RunningStats` to combine measurements from independent files. Each worker keeps only a count, a mean and a sum of squared deviations (M2). Merge partial results before computing the variance. Averaging the per-file variances loses the variation between files.

```python
from dataclasses import dataclass
from math import isclose

@dataclass
class RunningStats:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def merge(self, rhs: "RunningStats") -> None:
        if rhs.n == 0:
            return
        # 二つのグループの平均値の差を補正する。
        total = self.n + rhs.n
        diff = rhs.mean - self.mean
        self.m2 += rhs.m2 + diff**2 * self.n * rhs.n / total
        self.mean += diff * rhs.n / total
        self.n = total

    @property
    def variance(self) -> float:
        if self.n < 2:
            raise ValueError("need at least two observations")
        return self.m2 / (self.n - 1)

a, b = RunningStats(), RunningStats()
for value in [1, 2, 3]:
    a.add(value)
b.add(10)
a.merge(b)
assert a.n == 4 and isclose(a.mean, 4.0)
assert isclose(a.variance, 50 / 3)
```

| Sample | Count | Mean | M2 |
|:-------|------:|-----:|---:|
| left   | 3     | 2    | 2  |
| right  | 1     | 10   | 0  |
| merged | 4     | 4    | 50 |

> **Precision:** Floating-point addition is not associative. To reproduce results across runs, keep the merge order fixed. For a population variance, divide M2 by the total count rather than the count minus one. Do not round the intermediate means to the precision of the display.""",
)


# Short prompts with substantive follow-ups, not copied model completions.
DIALOGUES = (
    r"""User: A bag contains 4 red, 3 blue and 2 green tiles. Draw three. Given exactly two colors appear, what's the chance that blue is repeated? Compare sampling with and without replacement. Prove which probability is larger.

Assistant: <think>
Without replacement each unordered triple of distinct tiles has the same probability. Exactly two colors means one pair and one singleton, and the color of the pair is unique. The counts grouped by the repeated color are
\[
 R=\binom42(3+2)=30,\quad
 B=\binom32(4+2)=18,\quad
 G=\binom22(4+3)=7.
\]
The denominator is $30+18+7=55$. An independent check by subtraction gives
$\binom93-\binom43-\binom33-4\cdot3\cdot2=84-4-1-24=55$.
The blue fraction is $18/55$.

With replacement the draws are ordered and the same physical tile may occur twice. If color $i$ has $n_i$ tiles, there are three possible positions for the singleton, $9-n_i$ choices for that tile and $n_i^2$ choices for the remaining positions. The common factor of three cancels in the conditional ratio:
\[
 \frac{3^2(9-3)}{4^2(9-4)+3^2(9-3)+2^2(9-2)}
 =\frac{54}{80+54+28}=\frac13.
\]
The denominator before cancellation is $486$ out of $9^3=729$ equally likely draws. Comparing the two conditional fractions gives $1/3-18/55=(55-54)/165=1/165$.

The difference comes from the relative weights of the colors, not the ordering convention. Without replacement the ordered count for a blue pair contains $3\cdot2$ rather than $3^2$. The corresponding correction factors for red, blue and green are $3/4$, $2/3$ and $1/2$. Thus excluding identical tiles penalizes green pairs most and red pairs least. These factors compare ordered pairs of tiles of the same color.
</think>
**With replacement** gives the larger probability: $1/3$ versus $18/55$ without replacement, a difference of $1/165$.""",
    r"""User: 仓库盘点。序号相同的是重复上报。报废扣库存，调拨只改仓位。算每个仓位的结存。
序号,仓位,动作,数量
101,A,期初,38
102,B,期初,12
103,A,入库,15
104,A→B,调拨,9
104,A→B,调拨,9
105,B,出库,7
106,A,报废,2
107,B→A,调拨,4

Assistant: <think>104 去重。调拨不改总量：50 + 15 − 7 − 2 = 56。</think>
A：38 + 15 − 9 − 2 + 4 = 46。
B：12 + 9 − 7 − 4 = 10。
合计 56，与总量核对一致。

User: 实盘 A 有 45，B 有 12。用 JSON 列出差异，正数表示盘盈。

Assistant: ```json
{"A":{"book":46,"actual":45,"delta":-1},"B":{"book":10,"actual":12,"delta":2},"total_delta":1}
```

User: 如果只有一笔调拨记错，能解释吗？

Assistant: 不能。调拨不影响总数，实盘却比账面多 1。即使把 107 的数量从 4 改为 3，A 能对上，B 仍多 1。

User: 补充：105 实际发了 6 件。只改这一处呢？

Assistant: B 的账面变成 11，差异缩小到 +1；A 仍是 −1。此时总数相等，再把 107 改为 3，两仓就都对上了。

User: 能据此断定 107 记错了吗？

Assistant: 不能。把 104 的实际调拨量从 9 改成 10 也能得到同样的结存。要区分这两种情况，得查对应的出库单和签收记录。""",
    r"""User: Merge sorted readings into half-open time bins. Python one pass, no empty bins. Pairs are (second, value); return (start, count, mean). Handle timestamps before zero. Use O(1) space, reject out-of-order readings and support iterators that cannot be rewound.

Assistant: ```python
def bins(rows, width):
    if width <= 0:
        raise ValueError("width must be positive")
    start = last = None
    count = total = 0
    for t, value in rows:
        if last is not None and t < last:
            raise ValueError("unsorted input")
        last = t
        key = (t // width) * width
        if key != start:
            if count:
                yield start, count, total / count
            start, count, total = key, 0, 0
        count += 1
        total += value
    if count:
        yield start, count, total / count
```

User: Show the boundary cases in pytest.

Assistant: ```python
import pytest

@pytest.mark.parametrize("rows, expected", [
    ([], []),
    ([(-1, 8), (0, 3)], [(-5, 1, 8), (0, 1, 3)]),
    ([(4, 2), (4, 4), (5, 9)], [(0, 2, 3), (5, 1, 9)]),
    ([(0, 1), (15, 2)], [(0, 1, 1), (15, 1, 2)]),
])
def test_bins(rows, expected):
    assert list(bins(iter(rows), 5)) == expected

def test_unsorted():
    with pytest.raises(ValueError, match="unsorted"):
        list(bins([(3, 8), (2, 9)], 5))
```

User: Why not use int(t / width)?

Assistant: It truncates toward zero. For t = -1 and width = 5 that gives bin 0 instead of -5. Floor division also avoids converting large integer timestamps to floats.

User: Switch to bins centered on multiples of five for integer seconds.

Assistant: Replace the key with `((t + 2) // 5) * 5`. Bin 0 now spans −2 through 2, bin 5 spans 3 through 7. The first output field is the center, not the start.""",
    r"""User: 本地化这四条界面文案，译成日语。保留变量、换行和快捷键。
open=Open {name}
saved=Saved at {time}
quota={used} of {limit} MB used
discard=Discard changes?\nThis cannot be undone. (Esc to cancel)

Assistant: ```ini
open={name}を開く
saved={time}に保存しました
quota={limit} MB 中 {used} MB 使用中
discard=変更を破棄しますか？\nこの操作は取り消せません。（Esc でキャンセル）
```

User: 为什么 quota 调换了变量顺序？给个具体例子。

Assistant: 日语通常先说总量，再说已使用量。例如 used=32、limit=128，显示为「128 MB 中 32 MB 使用中」。变量名不变，渲染时按名称替换。

User: 如果程序只支持位置参数呢？用 Java 的格式写。

Assistant: `%2$d MB 中 %1$d MB 使用中`。传参仍是 `String.format(pattern, 32, 128)`，第二个参数先显示。

User: 校对这版德语：32 von 128 MB frei。有什么问题？

Assistant: 「frei」是剩余，不是已用。应写「32 von 128 MB belegt」。如果保留「frei」，就要改成「96 von 128 MB frei」。

User: 剩余量显示百分比，法语怎么写？给两种数值。

Assistant: 已用 32 MB 时，剩余 96/128 = 75 %，写「75 % disponibles」。已用 48 MB 时，剩余 80/128 = 62,5 %。法语小数用逗号，百分号前留不换行空格。

User: 空格的码点？

Assistant: U+00A0，HTML 写作 &nbsp;。""",
    r"""System: You are a rail booking assistant. Quote before booking. Confirm the route, fare and passenger count.
<tools>
{"name":"search","parameters":{"from":"str","to":"str","date":"YYYY-MM-DD"}}
{"name":"reserve","parameters":{"train":"str","adults":"int","children":"int"}}
</tools>

User: Elm to Bay, June 8, 2027. Two adults, one child. Cheapest direct train arriving by noon?

Assistant: <tool_call>{"name":"search","arguments":{"from":"Elm","to":"Bay","date":"2027-06-08"}}</tool_call>

Tool: {"currency":"EUR","fares":["adult","child"],"trains":[
{"id":"R8","dep":"07:55","arr":"10:18","changes":1,"prices":[21,9]},
{"id":"S4","dep":"08:30","arr":"11:52","changes":0,"prices":[26,13]},
{"id":"D2","dep":"09:15","arr":"12:06","changes":0,"prices":[19,8]},
{"id":"X3","dep":"09:40","arr":"11:35","changes":0,"prices":[31,0]}]}

Assistant: <think>R8 changes once; D2 arrives late. S4: 2×26+13=65. X3: 2×31+0=62.</think>
X3 is cheapest at €62. Book X3, Elm to Bay, June 8 at 09:40, two adults and one child?

User: Yes, reserve X3.

Assistant: <tool_call>{"name":"reserve","arguments":{"train":"X3","adults":2,"children":1}}</tool_call>

Tool: {"status":"held","reference":"BF92","seats":["6A","6B","6C"],"expires":"2027-06-02T18:00:00+02:00"}

Assistant: X3 seats 6A–6C are held under BF92 until 18:00 (UTC+2) on June 2. Payment is still required.

User: Is June 2 the travel date?

Assistant: June 2 is the payment deadline. Travel: June 8, 09:40–11:35.""",
    r"""System: You are a PostgreSQL reviewer. Give a corrected query.

User: Net March 2026 sales per customer (UTC), including customers without orders. One order can have multiple refunds. What's wrong with SUM(o.total - r.amount) after a left join? Tables: customers(id), orders(id, customer_id, placed_at timestamptz, total), refunds(order_id, amount).

Assistant: <think>A $90 order with refunds of $20 and $5 produces rows (90,20) and (90,5). The proposed sum is 70 + 85 = 155, but the net sale is 90 - 25 = 65. An order without refunds has a null amount; subtracting null produces null and SUM ignores it. COALESCE alone fixes the second problem but not the first.

Aggregating credits by order_id makes the join one-to-one for refunded orders. A missing credit is zero. Placing the March bounds in the join condition preserves customers who have no qualifying sales. The half-open interval includes all times on March 31 without making assumptions about fractional seconds. This is an order-month report: later refunds are charged against the purchase. A cash-flow report would require a refund timestamp.

Check: A has the order above; B has none; C has two $40 orders, one fully refunded. Expected totals: A = 65, B = 0, C = 40. The sum is 105, equal to gross sales of 170 less refunds of 65.
</think>
Aggregate refunds **before** joining, then handle both missing refunds and missing sales.

```sql
WITH credit AS (
  SELECT order_id, SUM(amount) AS paid
  FROM refunds GROUP BY order_id
)
SELECT c.id,
       COALESCE(SUM(o.total - COALESCE(r.paid, 0)), 0) AS net
FROM customers c
LEFT JOIN orders o ON o.customer_id = c.id
 AND o.placed_at >= TIMESTAMPTZ '2026-03-01 00:00+00'
 AND o.placed_at <  TIMESTAMPTZ '2026-04-01 00:00+00'
LEFT JOIN credit r ON r.order_id = o.id
GROUP BY c.id;
```""",
    r"""System: You are a command-line assistant. Diagnose from the transcript. Keep changes local to this project.

User: Why does my test pass from the repo but fail in CI?
$ pwd
/home/build/orbit
$ ls
pyproject.toml  src  tests  tools
$ python -m pytest -q
........ 8 passed
$ cd tools
$ python -m pytest ../tests -q
FileNotFoundError: [Errno 2] No such file or directory: 'tests/data/cities.csv'
$ head -6 ../tests/test_import.py
from pathlib import Path
from orbit import read_cities

def test_accents():
    rows = read_cities(Path("tests/data/cities.csv"))
    assert rows[0].name == "Łódź"

Assistant: The relative path starts at the process working directory. From tools it points to tools/tests/data/cities.csv. Resolve it relative to the test module instead.

```diff
-    rows = read_cities(Path("tests/data/cities.csv"))
+    path = Path(__file__).resolve().parent / "data" / "cities.csv"
+    rows = read_cities(path)
```

User: Verify both locations without changing the parent shell's directory.

Assistant: From the repository root:
```sh
python -m pytest -q tests &&
  (cd tools && python -m pytest -q ../tests)
```
The parentheses isolate the directory change. The second run starts only if the first succeeds.

User: New failure: 'ascii' codec can't decode byte 0xc5 in position 0. File starts with c5 81 c3 b3 64 c5 ba.

Assistant: Those bytes encode Łódź in UTF-8. Set the encoding explicitly in the CSV reader:

```python
with path.open("r", encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
```

User: Could I ignore decoding errors?

Assistant: That could turn Łódź into d under ASCII. Keep strict decoding so the test catches corrupted names. The correct byte sequence has seven bytes but only four code points. Test both lengths if the input format has a strict byte limit.""",
    r"""System: 你是编辑。根据采访记录核对稿件，保留事实和出处。

Q: 记录：
馆长：去年借阅 24 万册次，今年到 9 月底 21 万。去年同期是 18 万。
记者：新馆什么时候开？
馆长：东馆 4 月 6 日试开，5 月 1 日正式开馆。西馆 7 月闭馆整修，预计明年 2 月复开。
志愿者：周日延长两小时，仅限东馆阅览室，外借柜台五点照常关闭。

初稿：“全市图书借阅量同比下降 12.5%，两馆周日均可借书至晚上七时。”错在哪？

A: 21 万与 24 万分别是前三季度和全年，不能算同比。同期从 18 万升至 21 万，增幅约 16.7%。只有东馆阅览室延时，外借仍到五点。记录也没说明统计覆盖全市。

Q: 写一条标题和一句导语。

A: **前三季度借阅量同比增长约 16.7%**
据馆长介绍，今年前九个月借阅量达 21 万册次，比去年同期增加 3 万册次。

Q: 按时间整理开放安排，用 JSON。不要猜年份。

A: ```json
[
  {"馆":"东","时间":"4月6日","事项":"试开"},
  {"馆":"东","时间":"5月1日","事项":"正式开馆"},
  {"馆":"西","时间":"7月","事项":"闭馆整修"},
  {"馆":"西","时间":"明年2月","事项":"预计复开"}
]
```

Q: 四季度还要借出多少才能超过去年？

A: 若上述统计数字精确到册次，至少还需 30,001 册次。""",
)

# Standalone texts modeled on the genres observed after BOS, not generated samples.
TECHNICAL = (
    r"""**Student:** My least-squares solver returns zero residual on the training points, but the coefficients change sign when I print the inputs to six decimal places. How can a perfect fit be unstable?

**Professor:** Consider the two-column design
\[
 A=\begin{pmatrix}1&1\\1&1+\epsilon\\1&1-\epsilon\end{pmatrix},
 \qquad b=\begin{pmatrix}2\\2+\delta\\2-\delta\end{pmatrix}.
\]
Write $u=(1,1,1)^T$ and $v=(0,1,-1)^T$. Since $u^Tv=0$, the two contributions to the squared error separate:
$$\|Ax-b\|_2^2=3(x_1+x_2-2)^2+2(\epsilon x_2-\delta)^2.$$
For any nonzero $\epsilon$, the minimum is zero at $x_2=\delta/\epsilon$, $x_1=2-x_2$. A perturbation of size $10^{-6}$ in $\delta$ moves both coefficients by one unit when $\epsilon=10^{-6}$.

**Student:** Would forming the normal equations help?

**Professor:** It makes the arithmetic harder. The Gram matrix has trace $6+2\epsilon^2$ and determinant $6\epsilon^2$. Its small eigenvalue is asymptotic to $\epsilon^2$, so $\kappa_2(A^TA)\sim 6/\epsilon^2$. The columns can remain distinguishable in floating point after the diagonal correction in the Gram matrix has rounded away.

**Student:** Then QR solves the problem?

**Professor:** QR avoids squaring the condition number in the algorithm. It cannot recover information that was never measured. Report the well-determined sum separately. If the contrast matters, change the design to increase the spread in the second column, or state the prior used to regularize it.

**Student:** Which prediction should I trust?

**Professor:** At a new row $(1,1+t)$ the predicted response is $2+t\delta/\epsilon$. Interpolation with $|t|\le|\epsilon|$ amplifies the error in $\delta$ by at most one. At fixed nonzero $t$, extrapolation becomes arbitrarily sensitive as the original design collapses. A confidence band for the fitted curve should reflect this dependence on the location of the new individual measurement point.""",
    r"""Question. A nearest-neighbor random walk on $\{0,1,\ldots,N\}$ moves right with probability $p$ and left with probability $q=1-p$, where $0<p<1$. Both endpoints are absorbing. Starting at $i$, find the probability of absorption at $N$ and the expected time to absorption.

Solution. Let $\tau$ be the first visit to either endpoint. Conditional on survival, a run of $N$ right steps in the next $N$ trials guarantees absorption. Thus $\Pr_i(\tau>kN)\le (1-p^N)^k$, so the mean is finite.

Write $h_i=\Pr_i(X_\tau=N)$. Conditioning on the first step and rearranging gives
\[
 p(h_{i+1}-h_i)=q(h_i-h_{i-1}),\quad h_0=0,\ h_N=1.
\]
The increments form a geometric progression with ratio $r=q/p$. Summing and normalizing,
$$h_i=\frac{1-r^i}{1-r^N}\quad(p\ne q),\qquad h_i=i/N\quad(p=q).$$

For the mean duration $m_i$, the corresponding equation contains a source term:
$$m_i=1+p m_{i+1}+q m_{i-1},\qquad m_0=m_N=0.$$
When $p\ne q$, a particular solution is $-i/(p-q)$. Adding a multiple of the harmonic function $h_i$ enforces the right boundary condition, yielding $m_i=(Nh_i-i)/(p-q)$. At zero drift the linear ansatz fails. The second difference of $m_i$ must equal $-2$, and the unique quadratic satisfying both boundary values is $i(N-i)$.

As a check, with $N=2$ and $i=1$, exactly one step is required regardless of the bias. For a second check, take $p=2/3$, $N=3$, $i=1$. Then $r=1/2$, $h_1=4/7$, and $m_1=15/7$. Both values satisfy the two original recurrences at the starting point.""",
    r"""Separating instrumental broadening from unresolved rotation

We extracted spectra in concentric elliptical annuli and measured the width of an isolated emission line near 656.3 nm. Individual exposures were put on a common logarithmic wavelength grid before combination. On this grid a small Doppler shift is approximately a translation, with $\Delta v=c\,\Delta\ln\lambda$. Interpolation correlates adjacent bins; treating them as independent narrows the formal interval on the fitted width.

In the central aperture the fitted Gaussian dispersion was 52 km s⁻¹. Calibration lines gave a local instrumental dispersion of 28 km s⁻¹. Subtracting variances leaves $52^2-28^2=1920$ in squared velocity units. The corresponding dispersion, 43.8 km s⁻¹, is an upper bound on random motions under the model, not a direct estimate of turbulence.

A spatially unresolved velocity gradient also broadens the line. Let the centroid vary as $v(x)=v_0+gx$ across the slit. For constant surface brightness and a Gaussian spatial response of standard deviation $s$, averaging over position adds $g^2s^2$ to the variance. Taking $g=60$ km s⁻¹ arcsec⁻¹ and $s=0.5$ arcsec gives
\[
 \sigma_{\rm int}=\sqrt{1920-900}=31.9\ {\rm km\,s^{-1}}.
\]
The correction would differ for a centrally concentrated source, since the relevant spatial weights are the product of the brightness profile and the aperture response.

We tested this approximation by constructing a model cube at four times the native spatial sampling, shifting a narrow template according to the measured velocity field and convolving each wavelength plane with the seeing kernel. The simulated cube was then binned and fitted with the same procedure as the observations. Convolving a map of fitted dispersions instead would omit the variance of the local centroids.

Plot: The solid curve shows the aperture-integrated profile. The dashed curve includes instrumental broadening and the resolved velocity gradient but no intrinsic width. Residuals in the lower panel are divided by the estimated standard deviation of each spectral bin. The two shaded intervals were excluded from the fit because they overlap weak sky lines. Wavelengths are quoted in vacuum throughout; mixing air and vacuum wavelengths would shift the inferred centroid without producing a comparable change in dispersion. Check the calibration lines for asymmetry before interpreting broad wings.""",
    r"""The pooled estimate points in the wrong direction

A regional freight operator ran two dispatch policies on a mixture of urban and rural routes. The dispatchers could override the proposed assignment, so the final allocation was not randomized. The outcome was whether a parcel reached the depot before the last outbound connection.

                 Standard       Express
Urban             81 / 90         19 / 20
Rural              1 / 10         12 / 80
All routes        82 / 100        31 / 100

Express has a five percentage point advantage within each stratum. Yet pooling deliveries yields a 51 percentage point deficit. The two aggregate rates answer a question about different populations: nine tenths of the standard deliveries are urban, compared with only one fifth of the express deliveries.

For a target population with urban share w, direct standardization gives

    standard: 0.90w + 0.10(1 - w) = 0.10 + 0.80w
     express: 0.95w + 0.15(1 - w) = 0.15 + 0.80w

The standardized difference is independent of w in this example. The relative risk is not. In an evenly split population it is 0.55/0.50 = 1.10, whereas in a purely rural population it is 0.15/0.10 = 1.50. An assertion that the effect is homogeneous must specify the scale on which it is measured.

Two limitations remain. First, only ten rural deliveries used the standard policy. A single additional success would double the estimated success rate in that cell. Second, urgency may influence both the override decision and the chance of reaching the depot. Adjusting for route type alone cannot remove this source of selection bias.

For the next trial we would randomize dispatch policy within route and shift, record overrides separately, and retain the original assignments for the primary comparison. If several parcels share a vehicle, uncertainty estimates must account for their common departure time.

A dispatcher asked whether shipping twice as many parcels on each vehicle would halve the variance of the estimate. Suppose the correlation between outcomes on the same vehicle is 0.20 and vehicle loads are equal. Ten parcels then have a design effect of 1 + 9 × 0.20 = 2.8. With twenty parcels the factor rises to 4.8. The effective sample size per vehicle rises from 3.57 to 4.17, not to 7.14. Funding more independent vehicle departures would be a better investment.""",
    r"""逆流换热器的端差与可辨识性

某台逆流换热器运行稳定，热流体从 150 ℃ 降到 90 ℃，冷流体从 30 ℃ 升到 110 ℃。已知两侧均无相变，忽略散热，热侧热容量流率为 4 kW/K。有人认为冷侧出口温度超过热侧出口温度，测量结果必然有误。

这里混淆了同一端的温差和两个出口的温差。逆流布置下，冷侧出口靠近热侧入口。两端的传热温差分别为 150−110=40 K 和 90−30=60 K，沿程并未发生温度交叉。

热负荷 Q=4×(150−90)=240 kW，由能量守恒反算冷侧热容量流率为 240/(110−30)=3 kW/K。对数平均温差为
ΔTₘ=(60−40)/ln(60/40)≈49.33 K，
所以总传热系数与传热面积的乘积 UA≈4.87 kW/K。

仅凭这组稳态数据，不能把传热能力下降归因于某一侧结垢。管内对流、管壁导热、管外对流和污垢热阻以串联形式进入总热阻。即便知道面积，也只能由一次工况反推出它们的总和。

可在冷侧流量固定时改变热侧流量。若热侧换热系数满足 h=Cṁ⁰·⁸，且其余热阻近似不变，以 1/(UA) 对 ṁ⁻⁰·⁸ 作图，应得到一条直线。斜率反映热侧对流的贡献，截距仍包含冷侧、壁面及污垢各项，不能直接当作污垢热阻。各工况还应检查冷热侧的热量闭合误差，排除仪表漂移和环境散热的影响。""",
    r"""標本化周波数を変えると、なぜピークが移動するのか。

回転機の振動を測定したところ、標本化周波数が 48 kHz のときに 17 kHz、44.1 kHz のときに 13.1 kHz の鋭いピークが現れた。回転数と負荷は一定で、センサーも交換していない。

入力に 31 kHz の成分が含まれていると仮定すると、二つの測定結果を同時に説明できる。実数の正弦波を等間隔に標本化した場合、周波数 f と fs−f は、初期位相を適切に選べば同じ標本列を与える。したがって 48−31=17、44.1−31=13.1 となる。

ただし、この一致だけで発生源を特定したことにはならない。まずセンサーと増幅器の帯域を確認し、標本化周波数を 96 kHz に上げて再測定する。仮説が正しければ、今度は折り返しのない 31 kHz にピークが現れるはずである。

注意すべき点はフィルターの位置である。いったん標本化してしまうと、折り返した成分と実際に存在する 17 kHz の成分を、後段のデジタルフィルターだけで分離することはできない。

追加試験では、標本化周波数を固定したまま入力周波数を少しずつ上げる。例えば 48 kHz で記録しながら、信号発生器の出力を 30 kHz から 32 kHz まで掃引すれば、見かけのピークは 18 kHz から 16 kHz まで逆向きに移動する。この勾配の符号は、単一のスペクトルからは得られない情報である。実機では、入力振幅を一定に保ち、各周波数での減衰量も記録する。位相差も同時に測る。""",
    r"""Commissioning note: phase-sensitive detection of a weak optical signal

The detector output is modeled as v(t) = A cos(ωt + φ) + b + n(t), where b varies slowly compared with one modulation period. The reference generator supplies two unit-amplitude waveforms, cos(ωt) and −sin(ωt). Multiplying by each reference and averaging over an integer number of periods gives X = A cos φ / 2 and Y = A sin φ / 2 in the absence of noise. The minus sign in the second reference sets the phase convention.

During alignment the instrument reported X = −3.0 mV and Y = 4.0 mV. With the normalization above, the peak amplitude is 2√(X² + Y²) = 10.0 mV and the phase is atan2(4,−3) ≈ 126.87°. Taking the ordinary arctangent of Y/X would place the signal in the wrong quadrant. Check whether the front panel already applies a factor of two or reports RMS amplitude before comparing these values with a scope trace.

A small frequency mismatch changes the result qualitatively. For a rectangular integration window of duration T, the difference-frequency term is multiplied by sin(πΔfT)/(πΔfT). Its phase corresponds to the midpoint of the window. An offset of 0.25 Hz over a four-second acquisition is sufficient to null this term entirely. Lengthening the integration time is therefore counterproductive if the two oscillators drift apart.

The magnitude display also reads positive with the shutter closed. If the two quadratures are independent, zero-mean Gaussian variables with equal variance σ², their radius has a Rayleigh distribution with mean σ√(π/2). Subtracting that mean from every reading is not a general bias correction. For repeated measurements at a stable phase, average the signed quadratures first and compute the magnitude once.

A useful diagnostic is to reverse the optical modulation while leaving the electrical reference unchanged. The optical contribution changes sign; coherent pickup from the reference cable does not, provided that the reversal leaves the coupling path intact. Half the difference of the complex readings isolates the reversing component. Half their sum estimates the stationary background. Perform this subtraction before converting to polar coordinates: phase angles that straddle the branch cut cannot safely be averaged as ordinary real numbers. Repeating the reversal in the opposite order helps identify a slow baseline drift or a switching transient during the measurement.""",
    r"""Ausgleichung eines geschlossenen Nivellementzuges

Beim geometrischen Nivellement wurde der Ausgangspunkt A über die Zwischenpunkte B und C erneut erreicht. Die beobachteten Höhenunterschiede betragen +2,438 m, −0,716 m und −1,710 m. Die Summe sollte für einen geschlossenen Zug null sein. Der Widerspruch beträgt somit +12 mm.

Für die Teilstrecken von 0,8 km, 1,2 km und 2,0 km werden unabhängige Beobachtungen mit Varianzen proportional zur Streckenlänge angenommen. Die Gewichte sind daher umgekehrt proportional zur Länge. Gesucht sind Verbesserungen vᵢ, für die die gewichtete Quadratsumme minimal wird und die Bedingung Σvᵢ = −12 mm erfüllt ist.

Aus der Lagrange-Funktion
L = Σ(vᵢ² / sᵢ) + 2λ(Σvᵢ + 12)
folgt vᵢ = −λsᵢ. Mit einer Gesamtlänge von 4,0 km ergibt sich λ = 3 mm/km. Die Verbesserungen lauten −2,4 mm, −3,6 mm und −6,0 mm. Nach der Ausgleichung erhält man die Höhenunterschiede +2,4356 m, −0,7196 m und −1,7160 m.

Die zusätzlichen Dezimalstellen dienen nur der rechnerischen Kontrolle. Sie bedeuten nicht, dass die Höhen auf ein Zehntelmillimeter genau bestimmt wurden. Insbesondere liefert eine einzige unabhängige Bedingung kaum eine Grundlage für die Beurteilung der Zuverlässigkeit einzelner Messungen.

Ein grober Fehler kann sich auf alle drei ausgeglichenen Abschnitte verteilen. Zur Kontrolle empfiehlt sich eine weitere direkte Verbindung zwischen zwei Punkten des Netzes. Erst der Vergleich mehrerer Schleifenschlüsse erlaubt es, verdächtige Strecken separat nachzumessen.""",
)


PRACTICE = (
    r"""《南津行舟記》卷下校勘札記

「自石門而南，行十三里，至白沙渡。」甲本作「十三」，乙、丙兩本同作「三十」。舊校以二本合證，徑改甲本。今按：乙本第十四葉末行脫「潮退始可涉」五字，丙本亦脫；乙本補刻之「涉」字誤入次行「舟」字之下，丙本所收旁注位置恰與之合。丙本當出於乙本補刻之後，未可據本數定是非。

里數尚有內證。上文云「辰初發石門，巳正泊白沙」，下文又云「是日逆風，兩岸牽挽，時不及五里」。然而「時」究指一時辰，抑泛言一段時間，未可遽定。且「泊白沙」未必即抵渡口，故不宜據此推算行程，反改正文。

另檢沿江舊圖，石門與白沙之間有上下兩渡，同名而異地。圖旁小字注「下渡去上渡十七里」。十三與三十之差適為十七，疑兩讀所指本非一處。今仍底本作「十三」，出校存異，俟得別本或同時行旅日記再考。

附記：此次覆核所據乙本有初印、後印兩部。初印本版心下方「水」字末筆完好，後印本已有斷痕，兩部字行及魚尾位置悉同，當屬同版異印，不另立本號。凡補版所改而初印可辨者，校記分稱「乙初」「乙後」；殘損漫漶之字則注「闕」，不與原刻空格混同。卷末舊跋所署年月僅為抄跋之時，不據以推定全書刊年。此例各卷皆同。引文所用俗字，除涉異讀者外，一律照底本錄而不改。""",
    r"""Compte rendu de la fouille du secteur nord

La tranchée de fondation du mur M12 recoupe le remblai 204 et le sol de terre battue 207. Une mince couche de mortier, conservée au pied du parement oriental, recouvre à la fois le comblement de la tranchée et la surface du sol. Elle ne passe pas sous la première assise. Il s'agit donc probablement d'un dépôt lié à la mise en œuvre du mur et non du lit de pose d'un pavement antérieur.

Deux monnaies ont été recueillies dans le remblai 204. La plus récente a été frappée en 1642. Sous réserve d'une intrusion ultérieure, cette date fournit un terminus post quem pour le dépôt du remblai, puis pour le creusement de la tranchée. Elle ne date ni la construction initiale du bâtiment ni l'abandon de la pièce.

Le mobilier du puits P3 pose un autre problème. Les fragments d'un même pichet proviennent de trois niveaux séparés par des lentilles de sable. Les cassures se raccordent sans lacune et ne portent aucune trace de roulage. Ce remontage suggère un comblement rapide, mais il pourrait aussi résulter du rejet successif de déblais prélevés dans un même dépotoir.

Pour départager ces deux hypothèses, il faudra comparer les traces d'altération des surfaces de fracture et examiner en lame mince les contacts entre les couches. Une croûte de battance continue indiquerait que le sommet du premier dépôt est resté exposé avant l'apport suivant.

Enfin, le plan publié jusqu'ici fait passer la canalisation C8 sous le mur M12. La coupe montre au contraire que le conduit traverse une ouverture ménagée après la construction du mur : les briques sont taillées, les joints interrompus et le mortier de reprise déborde sur les parois du conduit. La similitude des matériaux ne suffit donc pas encore à attribuer ces deux ouvrages à une seule campagne de travaux. Il convient de distinguer la fabrication des briques de leur réemploi.""",
    r"""الفرق بين تسليم العمل وقبوله في الترجمة التحريرية

ورد في المسودة: «تبدأ مهلة المراجعة عند قبول النسخة النهائية». غير أن النص الأصلي يميز بين اللحظة التي يضع فيها المترجم الملف تحت تصرف المحرر واللحظة التي يقر فيها المحرر بمطابقته للمواصفات. وإذا استعملنا لفظ «القبول» في الموضعين أصبحت المراجعة لاحقة للقرار الذي يفترض أن تستند إليه.

الصياغة المقترحة: «تبدأ مهلة المراجعة من تاريخ تسلّم هيئة التحرير النسخة المعدّة للنشر، وتنتهي بإبلاغ المترجم بقرارها في شأن القبول أو بطلب تعديلات محددة».

ويلاحظ هنا أن «التسليم» يصف فعل المرسل، أما «التسلّم» فيصف فعل المتلقي. وقد يقع الفعلان في يومين مختلفين إذا أُرسل الملف في المساء ولم يُفتح إلا في صباح اليوم التالي.

أما عبارة «النسخة النهائية» فتوحي بأن باب التعديل قد أُغلق. لذلك استُعيض عنها بوصف يحدد الغرض من النسخة ولا يستبق نتيجة المراجعة.""",
    r"""Standby LX 47, sound 18 and the revolve. Hold the lighting change until the letter has actually left her hand. The line about the garden is no longer a reliable cue; she said it a full bar earlier in both runs this afternoon.

Act II, scene 3. Working copy for the deputy stage manager

Page 62, bottom. On the second knock, call S18 GO. The first knock comes from the actor behind the flat; the recorded reply should sound farther away. If the practical door sticks, do not repeat the effect. Wait for the latch to move before bringing up the strip of light along the threshold.

Page 63, bar 114. The conductor gives four beats in silence. Take LX47 on the upward sweep into the fourth beat, not on the downbeat of 115. The six-second crossfade is timed to reveal the empty chair just as the strings re-enter. The chair should be visible in silhouette before the face of the clock can be read.

Page 64. The letter falls. LX48 GO. This is a snap to the window special, not a full blackout. The audience must see the envelope lying where the next visitor will put his foot. The earlier version made his discovery look accidental; the director now wants us to know what he is about to do.

Changeover. The return to the kitchen is covered by twelve bars of music. The first eight may be repeated on the conductor's signal. If a repeat is needed, tell the followspot operator before the violin pickup so the entrance is not anticipated. Keep the kitchen practical at its previous level until the actor touches the switch.

Continuity note: the envelope used in Act III is the duplicate with the torn corner. The address faces the audience when it is pinned above the mantelpiece. The intact envelope goes back into the writing desk during the interval.

Amendment after the dress rehearsal. The offstage clock is now wound by the actor playing the visitor. Its first chime is live; sound 19 supplies the remaining five. Count from the impact of the hammer, not from the start of the winding action. The pause after the sixth stroke belongs to the actor. Do not use it as a cue for the next scene.

Please transfer the pencil marks to the touring copy. The venue cue numbers differ, but the bar numbers refer to the same piano reduction. Keep the original signed cue sheet with the score until both copies have been checked against the final dress rehearsal recording.""",
    r"""Violins I and II, rehearsal letter F

In the first edition the slur in bar 86 begins over the second quaver. The engraved parts place it over the first. The difference is audible: in the score the first note completes the preceding figure, whereas in the parts it becomes an accented upbeat to the next phrase. Use the reading in the score for the first statement. At the reprise the bass line has changed and the first note belongs to the new harmony. Keep the longer slur there.

Violas, bars 91–94. The repeated E is a suspension across the change of bass. Do not make a fresh attack on each tied note merely because the lower strings change bows. Stagger the bow changes by desk. The resolution to D should be audible without a swell; the oboe takes over that pitch and needs room to color it.

Horns in F. The written G in the second part sounds as C. At letter H it doubles the cellos at the octave, not the bassoons. Tune the open fifth with the cellos before adding the third in the clarinets. The chord changes function under the held note, so an adjustment that sounds clean in isolation may be conspicuous once the inner parts move.

At the transition from 6/8 to 3/4 the quaver remains constant. The conductor will give two dotted crotchets in the old bar and three crotchets in the new one. At dotted crotchet = 60 the new crotchet is 90, not 60. The bar lasts two seconds on either side of the change.

For the final run, begin four bars before F with the basses alone. Add the violas on the repeat, then the winds. When the first violins return, listen for the release of the suspension rather than the peak of the melody. The balance is right when the change of harmony remains clear with the tune played at full strength.

The printed diminuendo ends at the double bar. Extending it through the rest of the cadence leaves the pizzicato bass without a clear point of arrival. For the recording, mark the last sustained note with its full value and leave the release to the conductor. There will be a separate take of the closing chord for the edit; match the bow distribution and the seating of the brass to the preceding take. The editor needs the decay in the room as well as the attack of the final sustained string chord.""",
    r"""Informe de conservación. Retrato sobre lienzo

El examen con luz rasante revela una deformación en diagonal que parte del ángulo inferior izquierdo. La trama se desvía en la misma dirección, mientras que los hilos de la urdimbre conservan una separación casi regular. En el reverso se distinguen dos series de orificios de clavado. La segunda atraviesa una franja de pintura que hoy queda oculta tras el borde del bastidor.

La radiografía muestra que el contorno de la manga continúa más allá del límite visible. Esta observación es compatible con una reducción del formato, pero no demuestra que toda la superficie doblada estuviera destinada a quedar a la vista. En el borde superior la preparación cubre incluso la zona reservada al clavado original.

Bajo radiación ultravioleta se observa una fluorescencia verdosa bastante uniforme, interrumpida por manchas oscuras en la mejilla y el cuello. En una de ellas la pincelada cubre parcialmente los bordes de una grieta. La superposición permite situar esa intervención después de la formación de la grieta. La ausencia de fluorescencia, por sí sola, no permite fechar el retoque.

Se propone documentar por separado los límites de la tela, de la preparación y de la capa pictórica. Antes de modificar el formato conviene comparar los cuatro márgenes con las fotografías anteriores al último cambio de bastidor. La eventual recuperación de la manga no justifica reconstruir por analogía una parte del fondo para la que no se conserva evidencia material.

En la ficha de estado se emplearán símbolos distintos para las pérdidas de color, los levantamientos y los antiguos rellenos. Los tres fenómenos coinciden en la parte inferior del cuadro, pero requieren decisiones diferentes. Se adjuntará una imagen de detalle con escala y una toma general que permita localizar el fragmento sin recurrir a las coordenadas del marco actual. El marco podría sustituirse durante el tratamiento.""",
    r"""Royalty reconciliation for the autumn statement

The agreement pays the illustrator 6% of the publisher's net receipts on the first 5,000 copies sold and 8% thereafter. The threshold is cumulative across printings, but excludes complimentary copies. The higher rate applies only to units above the threshold. Returns reverse the royalty originally credited on the returned units.

At the end of June, net sales stood at 4,760 copies. The July invoice shows 400 copies at $12 net per copy. In September the distributor returned 60 copies from an identified spring shipment for which the publisher had received $10 per copy. The warehouse also sent 25 review copies to booksellers without charge.

The July sale crosses the threshold after 240 copies. The royalty on those copies is 240 × $12 × 0.06 = $172.80. The other 160 copies earn $153.60. The September credit belongs to the lower rate, so the deduction is 60 × $10 × 0.06 = $36.00. Net royalties for the period are $290.40, and closing sales are 5,100 copies.

The distributor's summary shows only 340 additional paid copies. Applying the two rates directly to that number would silently treat the returns as cancellations of the most recent sales. It would also assign the July selling price to copies invoiced in the spring. Neither assumption agrees with the contract or the credit note.

An advance of $250 remained unrecouped at the beginning of the period. With no other charges, the amount payable is $40.40. The author account should show the full royalty earned and a separate entry reducing the outstanding advance to zero. Replacing the earned amount with the cash payment would understate cumulative earnings on the next statement.

One remaining discrepancy concerns the foreign edition. The rights department included a translation license fee in the same receipts column as domestic book sales. The subsidiary rights clause allocates a share of that fee independently of the per-copy royalty. No sales figures are available from the licensee, and the license itself conveys no information about the number of copies actually distributed. Move the fee to a separate schedule and do not convert it to equivalent units by dividing by the domestic list price.

Before releasing the statement, attach the spring invoice to the return authorization so the lower rate can be traced without reopening the prior accounting period. Verify the currency of settlement against the original remittance advice before posting the license income.""",
    r"""口述史整理：同一班末班车的三个时间

第一位受访者说：“那年腊月我在车站值夜班，八点半吹哨，等运煤的车让了道，我们才开出去。”第二位受访者是沿线的邮递员：“八点一刻我就把邮袋交给了押运员，车上连盏灯都没有了。”第三位受访者坚持列车是九点过后离开的，因为他听见了广播里的整点报时。

整理初稿将三段话合并为“列车原定八点半开，因货车晚点推迟到九点”。复核录音后，这句话必须拆开。值班员只说吹哨，没有说那是发车信号；邮递员说的“车上”指的是站外接驳的邮车；听到报时的人在下游六公里的道口，看到的是列车通过，不是始发。

站务日志在当日二十时二十八分记有“闭塞请求”，二十时四十六分记“邻站承认”。发车栏却有一道斜线，与次页同一位置的记号相接。把两页摊平才看清，原来是装订前画的废栏线。不能把它解释成当晚停运。

后来找到的道口交接簿上，确有一条“二十一时零七分，客车尾灯不明”的记录，车次栏却只填了一个“同”字。它承接的是上行车次还是上一行的值班人姓名，要看原表格的竖线，不能只凭转录稿判断。

定稿保留三段原话，分别注明说话人的位置。编者按只列出可以互证的先后关系，不为始发时间补写一个看似准确的分钟数。未能核实的车次，在附录中暂列存疑。""",
)


MIXED = ARTICLES + DIALOGUES
SUPPLEMENTS = {
    "base": (),
    "articles": ARTICLES,
    "dialogues": DIALOGUES,
    "mixed": MIXED,
    "technical": MIXED + TECHNICAL,
    "practice": MIXED + PRACTICE,
    "extended": MIXED + TECHNICAL + PRACTICE,
}


def vocabulary(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != VOCAB_SHA:
        raise ValueError(f"RWKV vocabulary SHA-256 mismatch: {path}")
    table = {}
    for line in data.decode().splitlines():
        idx, rest = line.split(" ", 1)
        value = ast.literal_eval(rest.rsplit(" ", 1)[0])
        table[value.encode() if isinstance(value, str) else value] = int(idx)
    return table


def sequences(args, table):
    rows = rows_with_bos(args, table)
    if not args.no_bos:
        return rows
    if any(len(row) < 2 for row in rows):
        raise ValueError("--no-bos would leave an empty sequence")
    return [row[1:] for row in rows]


def rows_with_bos(args, table):
    if args.preset and SUPPLEMENTS[args.preset]:
        base = encode_text(CALIBRATION_TEXT.strip(), table, 8192, exact=True)
        return [base] + [
            encode_text(doc, table, 512, exact=True) for doc in SUPPLEMENTS[args.preset]
        ]
    if not args.tokens:
        return [probes(args, table)]
    rows = torch.load(args.tokens, weights_only=True, map_location="cpu")
    if isinstance(rows, torch.Tensor) and rows.ndim == 1:
        rows = [rows[: args.length]]
    elif isinstance(rows, torch.Tensor) and rows.ndim == 2:
        rows = rows.unbind()
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("--tokens expects 1D, [batch, time] or a list of 1D tensors")
    for ids in rows:
        if (
            not isinstance(ids, torch.Tensor)
            or ids.ndim != 1
            or ids.dtype not in (torch.int32, torch.int64)
            or not ids.numel()
            or ids.min() < 0
            or ids.max() >= 65536
            or ids[0] != 0
        ):
            raise ValueError(
                "Each sequence must contain valid integer IDs and start with BOS=0"
            )
    if sum(map(len, rows)) != args.length:
        raise ValueError("--length must equal the total positions across sequences")
    return [x.long() for x in rows]


def probes(args, table):
    docs = (
        [f.read_text(encoding="utf8") for f in args.calibration]
        if args.calibration
        else [CALIBRATION_TEXT]
    )
    return encode_text("\n\n".join(d.strip() for d in docs), table, args.length)


def encode_text(text, table, length, exact=False):
    # RWKV World: greedy longest byte prefix, not character-wise splitting.
    lengths = {}
    for token in table:
        lengths.setdefault(token[0], set()).add(len(token))
    lengths = {k: sorted(v, reverse=True) for k, v in lengths.items()}
    if not text.strip():
        raise ValueError("empty calibration corpus")
    b = text.encode()
    ids = [0]
    i = 0
    while len(ids) < length:
        if i >= len(b):
            raise ValueError(
                f"Calibration input provides {len(ids)} positions; need {length}. Supply additional files or reduce --length."
            )
        for size in lengths[b[i]]:
            if i + size <= len(b) and (idx := table.get(b[i : i + size])) is not None:
                ids.append(idx)
                i += size
                break
        else:
            raise ValueError("tokenization failed")
    if exact and i != len(b):
        raise ValueError("Built-in document exceeds its token budget")
    return torch.tensor(ids)


@triton.jit
def _wkv(R, W, K, V, A, B, Y, STATE, T, C: tl.constexpr):
    # A program carries a single FP32 row through the entire chunk.
    row = tl.program_id(0)
    batch = tl.program_id(1)
    col = (row // 64) * 64 + tl.arange(0, 64)
    address = STATE + (batch * C + row) * 64 + tl.arange(0, 64)
    s = tl.load(address)
    for t in range(T):
        pos = (batch * T + t) * C
        idx = pos + col
        decay = tl.exp(-0.6065306597 * tl.load(W + idx).to(tl.float32))
        sa = tl.sum(s * tl.load(A + idx).to(tl.float32), 0)
        s = (
            s * decay
            + sa * tl.load(B + idx).to(tl.float32)
            + tl.load(V + pos + row).to(tl.float32) * tl.load(K + idx).to(tl.float32)
        )
        tl.store(Y + pos + row, tl.sum(s * tl.load(R + idx).to(tl.float32), 0))
    tl.store(address, s)


def layer(x, first, z, i, chunk, batch=1):
    # Streaming prefill: never reset at a chunk boundary. x is updated in place.
    c = x.shape[1]
    h = {}

    def proj(role, inp):
        a = inp.float()
        if role not in h:
            h[role] = a.T @ a
        else:
            h[role].addmm_(a.T, a)
        return F.linear(inp, z[role + ".weight"])

    def norm(x, name):
        return F.layer_norm(x, (c,), z[name + ".weight"], z[name + ".bias"])

    def shift(u, prev):
        rows = u.view(batch, -1, c)
        shifted = torch.cat((prev, rows[:, :-1]), dim=1)
        return shifted.view_as(u) - u, rows[:, -1:]

    # A long row may span chunks. Short rows in a batch always fit in one chunk.
    assert batch == 1 or (len(x) <= chunk and len(x) % batch == 0)
    state = torch.zeros(batch, c, 64, device=x.device)
    prev_t = prev_c = x.new_zeros(batch, 1, c)
    a = {k[4:]: v for k, v in z.items() if k.startswith("att.")}
    for xx, v0 in zip(x.split(chunk), first.split(chunk)):
        u = norm(xx, "ln1")
        diff, prev_t = shift(u, prev_t)
        xr, xw, xk, xv, xa, xg = (u + diff * a["x_" + key] for key in "rwkvag")
        r = proj("att.receptance", xr)
        k = proj("att.key", xk)
        v = proj("att.value", xv)
        w = torch.sigmoid(a["w0"] + torch.tanh(xw @ a["w1"]) @ a["w2"])
        gate = torch.sigmoid(a["a0"] + (xa @ a["a1"]) @ a["a2"])
        g = torch.sigmoid(xg @ a["g1"]) @ a["g2"]
        kk = F.normalize((k * a["k_k"]).view(-1, 64), dim=-1, eps=1e-6).view_as(k)
        k = k * (1 + (gate - 1) * a["k_a"])
        if i == 0:
            v0.copy_(v)
        else:
            v = v + (v0 - v) * torch.sigmoid(a["v0"] + (xv @ a["v1"]) @ a["v2"])
        y = torch.empty_like(v)
        _wkv[(c, batch)](
            r, w, k, v, -kk, kk * gate, y, state, len(u) // batch, c, num_warps=1
        )
        y = F.group_norm(y, c // 64, a["ln_x.weight"], a["ln_x.bias"], eps=64e-5)
        skip = (r * k * a["r_k"].flatten()).view(-1, 64).sum(1, True) * v.view(-1, 64)
        xx.add_(proj("att.output", (y + skip.view_as(v)) * g))
        u = norm(xx, "ln2")
        diff, prev_c = shift(u, prev_c)
        f = proj("ffn.key", u + diff * z["ffn.x_k"])
        xx.add_(proj("ffn.value", torch.relu(f).square()))
    return {r: s.div_(len(x)) for r, s in h.items()}


def calibration_layer(x, first, z, i, chunk, lengths):
    # Share only the token-weighted second moments, never recurrent state.
    start = j = 0
    total = {}
    while j < len(lengths):
        width = lengths[j]
        batch = 1
        while (
            j + batch < len(lengths)
            and lengths[j + batch] == width
            and (batch + 1) * width <= chunk
        ):
            batch += 1
        end = start + width * batch
        part = layer(x[start:end], first[start:end], z, i, chunk, batch)
        if end - start == len(x):
            return part
        weight = (end - start) / len(x)
        for role, gram in part.items():
            if role in total:
                total[role].add_(gram, alpha=weight)
            else:
                total[role] = gram.mul_(weight)
        start, j = end, j + batch
    return total


def fit(x, importance, limit=15):
    if limit == 63:
        return fit6(x, importance)
    # Rows of superblocks; each contains 8 groups of 32.
    x = x.view(x.shape[0], -1, 8, 32)
    h = importance.view(1, -1, 8, 32)
    h = h / h.mean(-1, keepdim=True)
    mean = (x * h).mean(-1, keepdim=True)
    xmin = x.amin(-1, keepdim=True).clamp_max(0)
    xmax = x.amax(-1, keepdim=True).clamp_min(0)
    best = torch.full_like(mean, torch.inf)
    ds, ms = torch.zeros_like(mean), torch.zeros_like(mean)
    for clip in (1.0, 0.94, 0.86, 0.78):
        d = ((xmax - xmin) * (clip / limit)).clamp_min(1e-9)
        m = -xmin * clip
        for _ in range(4):
            q = ((x + m) / d).round().clamp_(0, limit)
            loss = ((q * d - m - x).square() * h).sum(-1, keepdim=True)
            win = loss < best
            best = torch.minimum(loss, best)
            ds, ms = torch.where(win, d, ds), torch.where(win, m, ms)
            # Weighted linear regression x = d*q - m with m >= 0.
            qm = (q * h).mean(-1, keepdim=True)
            var = ((q - qm).square() * h).mean(-1, keepdim=True)
            slope = (((q - qm) * (x - mean)) * h).mean(
                -1, keepdim=True
            ) / var.clamp_min(1e-12)
            d = torch.where((var > 1e-8) & (slope > 0), slope, d)
            m = (d * qm - mean).clamp_min_(0)
    # Round the two shared multipliers before selecting the six-bit subscales.
    best.fill_(torch.inf)
    scale, minimum = ds, ms
    for top in (63, 60):
        dd = (ds.amax(-2, keepdim=True) / top).half().clamp_min_(2**-24).float()
        dm = (ms.amax(-2, keepdim=True) / top).half().clamp_min_(2**-24).float()
        for shift in (0, -1, 1):
            sd = ((ds / dd).round() + shift).clamp_(1, 63)
            d = sd * dd
            # Keep the midpoint near the original one when adjusting d.
            sm = ((ms + (d - ds) * (limit / 2)) / dm).round().clamp_(0, 63)
            m = sm * dm
            q = ((x + m) / d).round().clamp_(0, limit)
            loss = (((q * d - m).half().float() - x).square() * h).sum(-1, keepdim=True)
            win = loss < best
            best = torch.minimum(loss, best)
            scale = torch.where(win, d, scale)
            minimum = torch.where(win, m, minimum)
        if top == 63:
            # A superblock must choose both multipliers together.
            first = best.sum(-2, True), scale, minimum, dd, dm
            best = torch.full_like(best, torch.inf)
    take = first[0] <= best.sum(-2, True)
    d, m, dd, dm = [
        torch.where(take, a, b) for a, b in zip(first[1:], (scale, minimum, dd, dm))
    ]
    return ((x + m) / d).round().clamp_(0, limit), d, m, dd, dm


def refine(w, h, q, d, m, iterations, limit=15):
    # Simultaneous coordinate descent. Check the full row's actual covariance
    # objective so interactions between proposed changes cannot worsen the row.
    def residual(code):
        return (code * d - m).half().float().view_as(w) - w

    def objective(e):
        grad = e @ h
        return grad, (grad * e).sum(1, True)

    diag = h.diagonal()
    err = residual(q)
    grad, loss = objective(err)
    for i in range(iterations):
        width = 32 if i < iterations // 2 else 128
        change = (-grad / diag).view_as(q)
        proposal = (q + change / d).round().clamp_(0, limit)
        delta = residual(proposal) - err
        gain = -(2 * grad + delta * diag) * delta
        loc = gain.view(len(w), -1, width).argmax(-1, True)
        prev = q.view(len(w), -1, width)
        candidate = prev.scatter(
            -1, loc, proposal.view_as(prev).gather(-1, loc)
        ).view_as(q)
        trial = residual(candidate)
        g, val = objective(trial)
        use = val < loss
        q = torch.where(use[:, :, None, None], candidate, q)
        loss = torch.minimum(loss, val)
        err, grad = torch.where(use, trial, err), torch.where(use, g, grad)
    return q


def pack(q, d, m, dd, dm, limit=15):
    s = (d / dd).round().byte().reshape(-1, 8)
    z = (m / dm).round().byte().reshape(-1, 8)
    scales = torch.cat(
        (
            s[:, :4] | ((s[:, 4:] >> 4) << 6),
            z[:, :4] | ((z[:, 4:] >> 4) << 6),
            (s[:, 4:] & 15) | ((z[:, 4:] & 15) << 4),
        ),
        1,
    )
    codes = q.byte().view(-1, 4, 2, 32)
    pairs = (codes[:, :, 0] & 15) | (codes[:, :, 1] << 4)
    mult = torch.cat((dd.reshape(-1, 1), dm.reshape(-1, 1)), 1).half().view(torch.uint8)
    if limit == 31:
        shifts = torch.arange(8, device=q.device, dtype=torch.uint8).view(1, 8, 1)
        high = ((codes.view(-1, 8, 32) >> 4) << shifts).sum(1, dtype=torch.uint8)
        return torch.cat((mult, scales, high, pairs.reshape(-1, 128)), 1).view(
            len(q), -1
        )
    return torch.cat((mult, scales, pairs.reshape(-1, 128)), 1).view(len(q), -1)


def feedback(w, h, limit=15):
    # Reverse Cholesky, up to four 256-weight K superblocks.
    k = w.shape[1]
    span = min(1024, k & -k)
    blocks = (
        h.view(k // span, span, k // span, span).diagonal(dim1=0, dim2=2).movedim(-1, 0)
    )
    u = torch.linalg.cholesky(blocks.flip((1, 2))).flip((1, 2)).contiguous()
    x = w.reshape(len(w), -1, span).transpose(0, 1)
    err = torch.empty_like(x)
    parts = []
    for i in range(0, span, 256):
        s = slice(i, i + 256)
        a = u[:, s, s].contiguous()
        target = x[:, :, s]
        if i:
            rhs = err[:, :, :i] @ u[:, :i, s]
            target = target - torch.linalg.solve_triangular(
                a, rhs, upper=True, left=False
            )
        imp = a.square().sum(-1)
        data = fit(
            target.transpose(0, 1).reshape(len(w), -1).contiguous(),
            imp.flatten(),
            limit,
        )
        q, d, m = data[:3]
        y = (q * d - m).half().float().reshape(len(w), -1, 256).transpose(0, 1)
        err[:, :, s] = y - x[:, :, s]
        parts.append(data)
    return [torch.stack(items, 2).flatten(1, 2) for items in zip(*parts)]


def quant(w, h, args, compensate=False):
    bits = args.bits
    if bits not in (4, 5, 6):
        raise ValueError(bits)
    limit = (1 << bits) - 1
    h = h / h.diag().mean().clamp_min(1e-12)
    h.diagonal().add_(args.damp)
    q, d, m, *scales = (
        feedback(w, h, limit)
        if compensate
        else fit(w.contiguous(), h.diagonal().contiguous(), limit)
    )
    if args.steps:
        q = refine(w, h, q, d, m, args.steps, limit)
    packed = pack6(q, d, *scales) if bits == 6 else pack(q, d, m, *scales, limit)
    return packed, (q * d - m).half().view_as(w)


def order(w, layers):
    features = []
    for name in [f"blocks.{i}.{r}.weight" for i in range(layers) for r in INPUTS] + [
        "head.weight"
    ]:
        f = w[name].cuda().float().square().mean(0).clamp_min(1e-20).log()
        features.append(f - f.mean())
    features = torch.stack(features, 1).cpu()

    def split(idx):
        if len(idx) == 64:
            return idx
        group = features[idx]
        axis = group.var(0).argmax()
        ids = idx[group[:, axis].argsort(stable=True)]
        return torch.cat(
            [
                split(t)
                for t in ids.split(
                    [len(idx) // 128 * 64, len(idx) - len(idx) // 128 * 64]
                )
            ]
        )

    return split(torch.arange(features.shape[0])).cuda()


def permute(z, h, p):
    for r in INPUTS:
        z[r + ".weight"] = z[r + ".weight"][:, p].contiguous()
        h[r] = h[r][p][:, p].contiguous()
    for k in [
        "att.output.weight",
        "ffn.value.weight",
        "ln1.weight",
        "ln1.bias",
        "ln2.weight",
        "ln2.bias",
        "att.w1",
        "att.a1",
        "att.g1",
        "att.v1",
        "ffn.x_k",
    ]:
        z[k] = z[k].index_select(0, p)
    for letter in "rwkvag":
        key = "att.x_" + letter
        z[key] = z[key].index_select(-1, p)


def fit6(x, importance=None):
    # Q6_K has 16 groups per superblock. Its signed 8-bit group scale
    # multiplies a shared FP16 scale; stored element codes are biased by 32.
    w = x.float().reshape(len(x), -1, 16, 16)
    if importance is None:
        h = 1.0
    else:
        h = importance.view(1, -1, 16, 16)
        h = h / h.mean(-1, keepdim=True)
    peak = w.gather(-1, w.abs().argmax(-1, True))
    unit = -peak / 32
    unit = torch.where(unit == 0, 1e-9, unit)

    def codes(s):
        return (w / s).round().clamp(-32, 31)

    best = torch.full_like(unit, torch.inf)
    scale = unit
    for factor in (1.0, 1.02, 1.05, 1.10):
        s = factor * unit
        for _ in range(3):
            q = codes(s)
            cost = ((q * s - w).square() * h).sum(-1, True)
            scale = torch.where(cost < best, s, scale)
            best = torch.minimum(cost, best)
            s = (q * w * h).sum(-1, True) / (q.square() * h).sum(-1, True).clamp_min(
                1e-12
            )
            s = torch.where(s == 0, unit, s)
    d = (scale.abs().amax(-2, True) / 127).half().clamp_min(2**-24).float()
    best.fill_(torch.inf)
    for offset in (0, -1, 1, -2, 2):
        mult = ((scale / d).round() + offset).clamp(-128, 127)
        mult = torch.where(mult == 0, 1.0, mult)
        s = mult * d
        q = codes(s)
        loss = (((s * q).half().float() - w).square() * h).sum(-1, True)
        use = loss < best
        if offset == 0:
            sub, idx = mult, q
        else:
            sub, idx = torch.where(use, mult, sub), torch.where(use, q, idx)
        best = torch.minimum(best, loss)
    step = sub * d
    return idx + 32, step, 32 * step, d


def pack6(q, step, d):
    sub = (step / d).round()
    v = q.byte()
    lo = (v & 15).view(-1, 2, 2, 64)
    low = (lo[:, :, 0] | (lo[:, :, 1] << 4)).flatten(1)
    h = (v >> 4).view(-1, 2, 4, 32)
    high = (
        h[:, :, 0] | (h[:, :, 1] << 2) | (h[:, :, 2] << 4) | (h[:, :, 3] << 6)
    ).flatten(1)
    out = torch.cat(
        [low, high, sub.byte().view(-1, 16), d.half().view(torch.uint8).reshape(-1, 2)],
        1,
    )
    return out.view(len(q), -1)


def q6(x, importance=None):
    # Token lookup has no dense input activation to use for feedback.
    q, step, offset, d = fit6(x, importance)
    return pack6(q, step, d), (q * step - offset).half().view_as(x)


def encode(w, h, args):
    # Each row is independent. Select by regularized logit error on calibration activations.
    h_reg = h / h.diag().mean()
    h_reg.diagonal().add_(args.damp)
    packed, error = None, None
    for compensate in (False, True):
        code, y = quant(w, h, args, compensate)
        e = y.float() - w
        score = ((e @ h_reg) * e).sum(1, True)
        if packed is None:
            packed, error = code, score
            continue
        take = score < error
        packed = torch.where(take, code, packed)
    return packed.cpu().numpy()


def joint_scale(w, h, args):
    # Probe each scale with the actual serializer, not an idealized bit budget.
    # One independent choice per 256 channels sharing GGUF multipliers.
    def centered(v):
        t = v.clamp_min(1e-15).log2().view(-1, 256)
        return (t - t.mean(1, True)).flatten()

    def cost(s):
        weight = w * s
        _, y = quant(weight, h / (s[:, None] * s[None, :]), args, True)
        e = (y.float() / s - w).view(len(w), -1, 256).transpose(0, 1)
        return ((e @ blocks) * e).sum((1, 2))

    blocks = (
        h.view(len(h) // 256, 256, len(h) // 256, 256)
        .diagonal(dim1=0, dim2=2)
        .movedim(-1, 0)
        .contiguous()
    )
    act = centered(h.diag().sqrt())
    amp = centered(w.square().mean(0).sqrt())
    best = torch.ones_like(act)
    initial = loss = cost(best)
    for direction in (act, act - amp, -amp):
        for amount in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0):
            exp = (direction * amount).clamp(-4, 4)
            for s in (exp.exp2(), exp.round().exp2()):
                val = cost(s)
                best = torch.where((val < loss).repeat_interleave(256), s, best)
                loss = torch.minimum(loss, val)
    print(
        f"Head scale fit: {float(loss.sum() / initial.sum()):.4f} block error ratio",
        flush=True,
    )
    return best


def writer_for(args, path, w, layers, table):
    c = w["emb.weight"].shape[1]
    writer = gguf.GGUFWriter(path, "rwkv7")
    writer.add_type("model")
    writer.add_name(args.checkpoint.name)
    direct = args.bits in (8, 16)
    if direct:
        writer.add_size_label(gguf.size_label(sum(t.numel() for t in w.values()), 0, 0, 0))
    match = re.search(r"ctx(\d+)", args.checkpoint.name)
    writer.add_context_length(args.context or (int(match[1]) if match else 65536))
    writer.add_embedding_length(c)
    writer.add_block_count(layers)
    hidden = w["blocks.0.ffn.key.weight"].shape[0]
    if not direct:
        writer.add_feed_forward_length(hidden)
        writer.add_head_count(0)
    writer.add_float32("rwkv7.attention.layer_norm_epsilon", 1e-5)
    writer.add_uint32("rwkv7.wkv.head_size", 64)
    for key, role in zip("wavg", ("decay", "iclr", "value_residual_mix", "gate")):
        block = 1 if key == "v" else 0
        writer.add_uint32(
            f"rwkv7.attention.{role}_lora_rank",
            w[f"blocks.{block}.att.{key}1"].shape[1],
        )
    # Preserve the original metadata order for each published format.
    if direct:
        writer.add_feed_forward_length(hidden)
        if args.bits == 16:
            writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
        writer.add_head_count(0)
    else:
        writer.add_quantization_version(2)
        writer.add_file_type(getattr(gguf.LlamaFileType, {
            4: "MOSTLY_Q4_K_M", 5: "MOSTLY_Q5_K_M", 6: "MOSTLY_Q6_K"
        }[args.bits]))
    tokens = ["<s>"] + [f"[PAD{i}]" for i in range(1, 65536)]
    types = [3] + [5] * 65535
    for token, index in table.items():
        tokens[index] = repr(token)[2:-1]
        types[index] = 1
    writer.add_tokenizer_model("rwkv")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    if not direct:
        writer.add_bos_token_id(0)
    writer.add_eos_token_id(0)
    if direct:
        writer.add_bos_token_id(0)
    if args.chat_template:
        writer.add_chat_template(args.chat_template.read_text(encoding="utf8"))
    if direct:
        writer.add_quantization_version(2)
        if args.bits == 8:
            writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    return writer


def small_tensors(z):
    for src, dst in (
        ("ln1", "attn_norm"),
        ("ln2", "attn_norm_2"),
        ("att.ln_x", "time_mix_ln"),
    ):
        for k in ("weight", "bias"):
            yield dst + "." + k, z[src + "." + k].float()
    yield "channel_mix_lerp_k.weight", z["ffn.x_k"].float()
    yield (
        "time_mix_lerp_fused.weight",
        torch.stack([z["att.x_" + s] for s in "rwkvag"]).view(6, 1, 1, -1).float(),
    )
    for k in ("r_k", "k_k", "k_a", "w0", "a0", "v0"):
        yield "time_mix_" + k + ".weight", z["att." + k].flatten().float()
    for letter in "wavg":
        for n in "12":
            key = letter + n
            x = z["att." + key].T
            yield (
                "time_mix_" + key + ".weight",
                x.float() if letter == "w" else x.half(),
            )


def weight_rows(w, p, tile):
    for r in w.split(tile):
        yield r.cuda().float().index_select(1, p)


def encode_embedding(w, p, tile):
    g, b = (w["blocks.0.ln0." + k].cuda().float()[p] for k in ("weight", "bias"))
    gamma, beta = g.clone(), b.clone()
    emb = w["emb.weight"]
    # A nearly constant normalized channel with a large affine gain amplifies
    # tiny Q6 errors. Estimate its distribution across the whole vocabulary.
    cols = (gamma.abs() > 50 * gamma.abs().median()).nonzero().flatten()
    if cols.numel():
        z = torch.cat(
            [
                F.layer_norm(t, (len(p),)).index_select(1, cols)
                for t in weight_rows(emb, p, tile)
            ]
        )
        std, mean = torch.std_mean(z, 0)
        keep = std < 0.125
        cols, std, mean = cols[keep], std[keep].clamp_min(0.001), mean[keep]
    if cols.numel():
        beta[cols] += gamma[cols] * mean
        gamma[cols] *= std
    # First fit codes under a diagonal approximation to the ln0 metric.
    # The floor limits tradeoffs against channels with a small affine gain.
    importance = gamma.square()
    importance += importance.mean().clamp_min(1e-12)
    parts = []
    moments = torch.zeros(4, len(p), device=p.device, dtype=torch.float64)
    decoded = torch.empty(emb.shape, device=p.device, dtype=torch.float16)

    def norm(x, a, bias):
        return F.layer_norm(x.half(), (len(p),), a.half(), bias.half()).float()

    start = 0
    for x in weight_rows(emb, p, tile):
        y = norm(x, g, b)
        if cols.numel():
            # Map z -> (z-mean)/std, compensating in ln0 above. This is
            # approximate because changing a few entries also changes row moments.
            v = (x.var(1, unbiased=False, keepdim=True) + 1e-5).sqrt()
            r = F.layer_norm(x, (len(p),)).index_select(1, cols)
            x[:, cols] += ((r - mean) / std - r) * v
        packed, approx = q6(x, importance)
        parts.append(packed.cpu().numpy())
        decoded[start : start + len(x)] = approx
        start += len(x)
        z = F.layer_norm(approx.float(), (len(p),))
        for dest, term in zip(moments, (z, y, z.square(), z * y)):
            dest.add_(term.sum(0))

    # Regress the original FP16 outputs on the decoded, normalized embeddings.
    # Each entry in the vocabulary is observed once, without calibration tokens.
    mz, my, zz, zy = moments / len(emb)
    slope = (zy - mz * my) / (zz - mz.square()).clamp_min(1e-12)
    intercept = my - slope * mz
    slope, intercept = slope.half().float(), intercept.half().float()
    # Accept per channel only after rounding the parameters AND the output.
    losses = torch.zeros(2, len(p), device=p.device, dtype=torch.float64)
    for x, approx in zip(weight_rows(emb, p, tile), decoded.split(tile)):
        y = norm(x, g, b)
        losses[0] += (norm(approx, gamma, beta) - y).square().sum(0)
        losses[1] += (norm(approx, slope, intercept) - y).square().sum(0)
    take = losses[1] < losses[0]
    gamma = torch.where(take, slope, gamma)
    beta = torch.where(take, intercept, beta)
    stats = {
        "embedding_rescaled_channels": cols.numel(),
        "embedding_refit_channels": int(take.sum()),
        "embedding_ln0_sse_ratio": float(
            losses.amin(0).sum() / losses[0].sum().clamp_min(1e-30)
        ),
    }
    return np.concatenate(parts), gamma, beta, stats


def validate(w):
    v, c = w["emb.weight"].shape
    layers = 1 + max(int(k.split(".")[1]) for k in w if k.startswith("blocks."))
    if v != 65536 or c % 256 or layers < 2 or w["head.weight"].shape != (v, c):
        raise ValueError(
            "Requires RWKV-7 World with 65536 vocabulary and width divisible by 256"
        )
    hidden = w["blocks.0.ffn.key.weight"].shape[0]
    if hidden % 256:
        raise ValueError("FFN intermediate width must be divisible by 256")
    for i in range(layers):
        prefix = f"blocks.{i}."
        if w[prefix + "att.r_k"].shape != (c // 64, 64):
            raise ValueError(f"Expected 64-wide RWKV-7 heads in layer {i}")
        for r in ROLES:
            expected = (
                (hidden, c)
                if r == "ffn.key"
                else (c, hidden)
                if r == "ffn.value"
                else (c, c)
            )
            if w[prefix + r + ".weight"].shape != expected:
                raise ValueError(f"Unexpected shape: {prefix + r}")
    return layers, c


def layer_weights(w, i):
    prefix = f"blocks.{i}."
    z = {
        k[len(prefix) :]: t.squeeze().cuda().half()
        for k, t in w.items()
        if k.startswith(prefix)
    }
    if i == 0:
        # The first layer supplies v_first; its own v-residual branch is unused.
        for n in "012":
            z["att.v" + n] = z["att.a" + n]
    return z


def load_checkpoint(source, work):
    options = dict(weights_only=True, mmap=True, map_location="cpu")
    try:
        return torch.load(source, **options)
    except RuntimeError as exc:
        if "unable to mmap" not in str(exc) or "Cannot allocate memory" not in str(exc):
            raise
    # WSL can reject private mappings larger than RAM + swap. Never share
    # writable pages with the original checkpoint.
    replica = work / "checkpoint.pth"
    print("Private mmap unavailable; using a temporary local copy", flush=True)
    shutil.copyfile(source, replica)
    with torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
        return torch.load(replica, **options)


def direct_tensors(w, layers, bits):
    """Yield unpermuted weights in checkpoint (FP16) or llama.cpp (Q8_0) order."""
    dense = Q.F16 if bits == 16 else Q.Q8_0
    shared = {"token_embd.weight": (w["emb.weight"], dense)}
    for suffix in ("weight", "bias"):
        shared["token_embd_norm." + suffix] = (w["blocks.0.ln0." + suffix], Q.F32)
        shared["output_norm." + suffix] = (w["ln_out." + suffix], Q.F32)
    shared["output.weight"] = (w["head.weight"], dense)
    if bits == 8:
        yield from sorted(shared.items())
    else:
        yield "token_embd.weight", shared.pop("token_embd.weight")
    for i in range(layers):
        prefix = f"blocks.{i}."
        z = {k[len(prefix):]: t.squeeze() for k, t in w.items() if k.startswith(prefix)}
        if i == 0:
            for n in "012":
                z["att.v" + n] = z["att.a" + n]
        tensors = {k: (t, Q.F32 if t.dtype == torch.float32 else Q.F16)
                   for k, t in small_tensors(z)}
        for role in ROLES:
            key = role.replace("att.", "time_mix_").replace("ffn.", "channel_mix_")
            tensors[key + ".weight"] = (z[role + ".weight"], dense)
        if bits == 8:
            order = sorted(tensors)
        else:
            # Layer zero has a dummy value branch interleaved with the a tensors.
            mix = ("v1 a1 v2 a2 v0 a0 g1 g2" if i == 0 else "a1 a2 a0 g1 g2 v2 v1 v0")
            order = ["attn_norm.weight", "attn_norm.bias", "attn_norm_2.weight", "attn_norm_2.bias"]
            if i == 0:
                for key in ("token_embd_norm.weight", "token_embd_norm.bias"):
                    tensors[key] = shared.pop(key)
                    order.append(key)
            roles = f"lerp_fused w0 r_k w1 w2 {mix} k_k k_a receptance key value output ln"
            order += ["time_mix_" + k + ".weight" for k in roles.split()]
            order += ["time_mix_ln.bias", "channel_mix_lerp_k.weight",
                      "channel_mix_key.weight", "channel_mix_value.weight"]
        for key in order:
            name = key if key.startswith("token_embd_norm.") else f"blk.{i}.{key}"
            yield name, tensors[key]
    if bits == 16:
        yield from shared.items()


def direct_data(t, kind, tile):
    if kind != Q.Q8_0:
        data = t.to(torch.float16 if kind == Q.F16 else torch.float32).contiguous().numpy()
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite direct export tensor")
        return data
    block, size = gguf.GGML_QUANT_SIZES[kind]
    data = np.empty((len(t), t.shape[1] // block * size), dtype=np.uint8)
    for start in range(0, len(t), tile):
        # Match llama.cpp's FP16 input precision without an intermediate GGUF.
        rows = t[start:start + tile].half().float().numpy()
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite Q8_0 input")
        data[start:start + len(rows)] = gguf.quants.quantize(rows, kind)
    return data


def build_direct(args, path, stats):
    w = load_checkpoint(args.checkpoint, path.parent)
    layers, c = validate(w)
    stats.update(layers=layers, width=c, bits=args.bits)
    writer = writer_for(args, path, w, layers, vocabulary(args.vocab))
    # Register shapes first so the writer never holds a second model in RAM.
    try:
        for name, (t, kind) in direct_tensors(w, layers, args.bits):
            block, size = gguf.GGML_QUANT_SIZES[kind]
            writer.add_tensor_info(name, t.shape, np.dtype(np.float32),
                                   t.numel() // block * size, raw_dtype=kind)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for _, (t, kind) in direct_tensors(w, layers, args.bits):
            writer.write_tensor_data(direct_data(t, kind, args.tile))
    finally:
        writer.close()


def build(args, path, stats):
    start = time.perf_counter()
    w = load_checkpoint(args.checkpoint, path.parent)
    layers, c = validate(w)
    table = vocabulary(args.vocab)
    rows = sequences(args, table)
    lengths = list(map(len, rows))
    ids = torch.cat(rows)
    stats.update(
        calibration_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        tokens=len(ids),
        sequence_lengths=lengths,
        calibration_bos=not args.no_bos,
        unique_tokens=len(ids.unique()),
        damp=args.damp,
        steps=args.steps,
        layers=layers,
        width=c,
        bits=args.bits,
    )
    writer = writer_for(args, path, w, layers, table)
    kind = Q[f"Q{args.bits}_K"]

    def put(name, t, dtype=None):
        data = t.contiguous().cpu().numpy() if torch.is_tensor(t) else t
        writer.add_tensor(name, data, raw_dtype=dtype)

    def norm(x, name):
        weight, bias = (w[name + "." + k].cuda().half() for k in ("weight", "bias"))
        return F.layer_norm(x, (c,), weight, bias)

    def seconds():
        torch.cuda.synchronize()
        return time.perf_counter()

    ids = ids.cuda()
    p = order(w, layers)
    x = norm(w["emb.weight"].cuda().half()[ids], "blocks.0.ln0")
    first = torch.empty_like(x)
    setup = seconds()
    stats["setup_s"] = setup - start
    print(
        f"RWKV-7: {layers} layers, width {c}, {len(ids)} positions, {kind.name} incl. output",
        flush=True,
    )
    emb, gamma, beta, emb_stats = encode_embedding(w, p, args.tile)
    stats.update(emb_stats)
    put("token_embd_norm.weight", gamma)
    put("token_embd_norm.bias", beta)
    put("token_embd.weight", emb, Q.Q6_K)
    t = seconds()
    stats["embedding_s"] = t - setup
    prefill = body = 0.0
    for i in range(layers):
        z = layer_weights(w, i)
        h = calibration_layer(x, first, z, i, args.chunk, lengths)
        pivot = seconds()
        prefill += pivot - t
        permute(z, h, p)
        # A paired hidden permutation commutes with the ReLU-squared activation.
        score = z["ffn.value.weight"].float().abs().topk(16, 0).values.square().mean(0)
        idx = score.argsort(stable=True)
        z["ffn.key.weight"] = z["ffn.key.weight"].index_select(0, idx)
        z["ffn.value.weight"] = z["ffn.value.weight"].index_select(1, idx)
        h["ffn.value"] = h["ffn.value"].index_select(0, idx).index_select(1, idx)
        prefix = f"blk.{i}."
        for k, v in small_tensors(z):
            put(prefix + k, v)
        for role in ROLES:
            name = role.replace("att.", "time_mix_").replace("ffn.", "channel_mix_")
            matrix = z.pop(role + ".weight")
            gram = h.pop(role)
            if not torch.isfinite(gram.diagonal()).all():
                raise ValueError(f"Non-finite calibration values in layer {i} {role}")
            parts = []
            for row in matrix.split(args.tile):
                packed, _ = quant(row.float(), gram, args, True)
                parts.append(packed.cpu().numpy())
            put(prefix + name + ".weight", np.concatenate(parts), kind)
            del gram, matrix
        del z, h
        t = seconds()
        body += t - pivot
        if (i + 1) % 4 == 0 or i + 1 == layers:
            print(
                f"layers {i + 1}/{layers}: calibration {prefill:.2f}s, packing {body:.2f}s",
                flush=True,
            )
    stats.update(prefill_s=prefill, body_s=body)
    del first
    x = norm(x, "ln_out").index_select(1, p)
    h = torch.zeros(c, c, device="cuda")
    for a in x.split(args.chunk):
        y = a.float()
        h.addmm_(y.T, y)
    h /= len(x)
    if not torch.isfinite(h).all():
        raise ValueError("Non-finite head covariance")
    head = w["head.weight"]
    s = joint_scale(head[::32].cuda().float().index_select(1, p), h, args)
    h = h / (s[:, None] * s[None, :])
    for suffix in ("weight", "bias"):
        put("output_norm." + suffix, w["ln_out." + suffix].cuda().float()[p] / s)
    put(
        "output.weight",
        np.concatenate(
            [encode(row * s, h, args) for row in weight_rows(head, p, args.tile)]
        ),
        kind,
    )
    t2 = seconds()
    stats["head_s"] = t2 - t
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    g = gguf.GGUFReader(path)
    names = {t.name: t for t in g.tensors}
    if len(names) != 6 + 28 * layers or names["output.weight"].tensor_type != kind:
        raise RuntimeError("GGUF verification failed")
    for tensor in g.tensors:
        if tensor.tensor_type in (Q.F32, Q.F16) and not np.isfinite(tensor.data).all():
            raise ValueError(f"Nonfinite tensor: {tensor.name}")
    stats["write_check_s"] = seconds() - t2


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    assets = Path(__file__).resolve().parents[1] / "assets"
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument(
        "--bits",
        type=int,
        choices=(4, 5, 6, 8, 16),
        default=4,
        help="Calibrated Q4/Q5/Q6 with Q6_K embeddings, or direct Q8_0 (8) / FP16 (16).",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=assets / "rwkv_vocab_v20230424.txt",
        help="Local RWKV World vocabulary",
    )
    parser.add_argument(
        "--chat-template", type=Path, default=assets / "fla-common/chat_template.jinja",
        help="Jinja template embedded in the GGUF",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--preset",
        choices=tuple(SUPPLEMENTS),
        help="mixed = base + articles + dialogues; extended (default) adds all 16 specialist texts",
    )
    group.add_argument(
        "--calibration",
        type=Path,
        nargs="+",
        help="Concatenate UTF-8 files into a single sequence",
    )
    group.add_argument(
        "--tokens",
        type=Path,
        help=".pt tensor [T], [B,T] or list of independent rows, each starting with 0",
    )
    parser.add_argument(
        "--length",
        type=int,
        help="Total calibration positions before optional removal of BOS tokens",
    )
    parser.add_argument(
        "--no-bos",
        action="store_true",
        help="Remove exactly one initial 0 per calibration sequence, without adding padding",
    )
    parser.add_argument(
        "--context",
        type=int,
        help="GGUF context length (default: parse ctxNNN from filename or 65536)",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=4096,
        help="Streaming prefill chunk size, preserves state",
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=2048,
        help="Rows per quantization tile; reduce for smaller GPUs",
    )
    parser.add_argument(
        "--steps", type=int, default=20, help="Coordinate refinement iterations"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--damp",
        type=float,
        default=0.10,
        help="Diagonal damping relative to mean power (default: 0.10)",
    )
    args = parser.parse_args()
    if args.preset is None and not args.tokens and not args.calibration:
        # Preserve the original CLI for explicit short prefixes of the base text.
        args.preset = {None: "extended", 16384: "mixed", 24576: "extended"}.get(
            args.length
        )
    if args.preset:
        required = 8192 + 512 * len(SUPPLEMENTS[args.preset])
        if args.length not in (None, required):
            parser.error(f"{args.preset} requires {required} positions")
        args.length = required
    if args.length is None:
        args.length = 8192
    if (
        min(args.length, args.chunk, args.tile) < 1
        or args.steps < 0
        or not 0 < args.damp <= 1
        or (args.context is not None and args.context < 1)
    ):
        parser.error("Use positive lengths, nonnegative steps and 0 < damp <= 1")
    direct = args.bits in (8, 16)
    label = {8: "Q8_0", 16: "FP16"}.get(args.bits, f"Q{args.bits}_K")
    out = args.output or args.checkpoint.with_suffix(f".{label}.gguf")
    if not args.chat_template.read_text(encoding="utf-8").strip():
        parser.error("Cannot embed an empty chat template")
    if out.exists() or out.resolve() == args.checkpoint.resolve():
        parser.error(f"Refusing to overwrite {out}")
    if not direct and not torch.cuda.is_available():
        parser.error("CUDA is required")
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    stats = {"torch": str(torch.__version__)}
    if not direct:
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision("highest")
        stats.update(gpu=torch.cuda.get_device_name(), triton=triton.__version__)
    with (
        tempfile.TemporaryDirectory(dir=out.parent, prefix=".quantize-") as tmp,
        torch.inference_mode(),
    ):
        path = Path(tmp) / "writing.gguf"
        if direct:
            build_direct(args, path, stats)
        else:
            build(args, path, stats)
        os.link(path, out)
    stats.update(
        total_s=time.perf_counter() - t,
        bytes=out.stat().st_size,
        output=str(out),
    )
    if not direct:
        stats.update(peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                     peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30)
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
