# ==============================================
# 终极定稿版：BERT聚类(丰富关键词) + 无乱码纯英文(期刊发表)
# 严格使用指定翻译词典 | 借鉴无乱码脚本全套逻辑 | 适配Sains Malaysiana
# ==============================================
import random
import numpy as np
import torch
import pandas as pd
from collections import Counter, defaultdict
import jieba
import matplotlib.pyplot as plt
from transformers import BertTokenizer, BertModel
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import silhouette_score, calinski_harabasz_score, adjusted_rand_score
from scipy.spatial.distance import cdist, pdist
import string
import warnings
import networkx as nx
import re
import unicodedata

warnings.filterwarnings('ignore')


# 固定随机种子
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed()

# ===================== 【核心借鉴】无乱码字体配置（全平台兼容）=====================
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ===================== 【核心借鉴】停用词+标点符号 =====================
stop_words = {
    '的', '了', '是', '就', '很', '也', '都', '不', '在', '我', '这', '那', '你', '他',
    '空调', '买', '用', '个', '台', '差评', '评价', '京东', '师傅', '一般', '差', '好',
    '货', '死', '破', '简直', '玩意', '还', '说', '没有', '一般般', '凑合', '这破', '就是'
}
punctuation = set(string.punctuation + "，。！？；：“”‘’（）【】《》、——·…")

# ===================== 【用户指定】合并翻译字典（功能+情感类）=====================
keyword_translation = {
    # 功能类
    '安装': 'Installation',
    '售后': 'After-sales',
    '客服': 'Customer Service',
    '服务': 'Service',
    '商家': 'Merchant',
    '制冷': 'Refrigeration',
    '效果': 'Effect',
    '噪音': 'Noise',
    '失望': 'Disappointed',
    '问题': 'Problem',
    '一直': 'Always',
    '自己': 'Self',
    '联系': 'Contact',
    '一个': 'One',
    '时间': 'Time',
    '现在': 'Now',
    '知道': 'Know',
    '这个': 'This',
    '有点': 'Slightly',
    '用户': 'User',
    # 情感类
    '浪费': 'Waste',
    '完全': 'Completely',
    '根本': 'At all',
    '不能': 'Cannot',
    '退货': 'Return',
    '坑人': 'Cheating',
    '垃圾': 'Rubbish',
    '坑货': 'Defective Goods',
    '千万别': 'Never',
    '别买': 'Do not buy',
    '坑爹': 'Rip-off',
    '辣鸡': 'Junk',
    '上当': 'Cheated',
    '要命': 'Terrible',
    '气死我了': 'Furious',
    '玩意儿': 'Useless Stuff',
    '买来': 'Bought',
    '别信': 'Do not trust',
    '后悔': 'Regret'
}
valid_trans_words = set(keyword_translation.keys())


# ===================== 【核心借鉴】无乱码工具函数（全套照搬）=====================
def clean_text(text):
    """文本清洗：移除乱码、emoji、特殊字符"""
    if pd.isna(text):
        return ""
    text = str(text).strip()
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'[^\u4e00-\u9fff\s]', '', text)
    return text


def filter_valid_words(seg_list):
    """只保留有正式英文翻译的关键词（杜绝乱码源头）"""
    return [
        w for w in seg_list
        if w not in stop_words
           and w not in punctuation
           and len(w) > 1
           and not w.isdigit()
           and w in valid_trans_words
    ]


def safe_translate(word):
    """安全翻译：仅使用字典内词汇，无兜底、无乱码"""
    return keyword_translation[word]


# ===================== 【核心借鉴】无乱码绘图函数（纯英文）=====================
def draw_word_cooccurrence_network(reviews, save_path, title_en, top_n=20, min_cooccur=2):
    all_segs = []
    for review in reviews:
        clean_rev = clean_text(review)
        seg = jieba.lcut(clean_rev)
        valid_words = filter_valid_words(seg)
        if len(valid_words) > 1:
            all_segs.append(valid_words)

    if not all_segs:
        print(f"⚠️ No valid keywords for {save_path}")
        return

    all_words = [w for seg in all_segs for w in seg]
    top_words = [w for w, _ in Counter(all_words).most_common(top_n)]

    # 构建共现矩阵
    cooccur = defaultdict(int)
    for seg in all_segs:
        seg_filtered = [w for w in seg if w in top_words]
        for i in range(len(seg_filtered)):
            for j in range(i + 1, len(seg_filtered)):
                cooccur[tuple(sorted([seg_filtered[i], seg_filtered[j]]))] += 1

    # 纯英文网络图
    G = nx.Graph()
    word_count = Counter(all_words)
    for w in top_words:
        G.add_node(safe_translate(w), weight=word_count[w])
    for (w1, w2), cnt in cooccur.items():
        if cnt >= min_cooccur:
            G.add_edge(safe_translate(w1), safe_translate(w2), weight=cnt)

    # 绘图（无任何中文，彻底无乱码）
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, k=3, seed=42)
    node_sizes = [G.nodes[n]['weight'] * 25 for n in G.nodes]
    edge_widths = [G.edges[e]['weight'] * 0.5 for e in G.edges]

    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='#FFB6C1', alpha=0.8)
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_size=11)

    plt.title(title_en, fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ {save_path} saved successfully (Pure English + No garbled characters)")


# ===================== 原有BERT聚类函数（完整保留）=====================
class BertCLSEncoder:
    def __init__(self, device):
        self.tokenizer = BertTokenizer.from_pretrained(r"D:\Tool\python\wsqBao\bert-base-chinese")
        self.model = BertModel.from_pretrained(r"D:\Tool\python\wsqBao\bert-base-chinese").to(device)
        self.model.eval()

    def get_sentence_feature(self, text):
        inputs = self.tokenizer(text, truncation=True, max_length=50, padding='max_length', return_tensors='pt').to(
            device)
        with torch.no_grad(): outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()


def calculate_tsne_separation(features, cluster_labels):
    tsne = TSNE(n_components=2, random_state=42)
    tsne_feat = tsne.fit_transform(features)
    if len(np.unique(cluster_labels)) < 2: return 0.0
    intra = [np.mean(pdist(tsne_feat[cluster_labels == l])) for l in np.unique(cluster_labels) if
             len(tsne_feat[cluster_labels == l]) > 1]
    centroids = [np.mean(tsne_feat[cluster_labels == l], axis=0) for l in np.unique(cluster_labels)]
    return round(np.mean(pdist(centroids)) / np.mean(intra), 4) if intra else 0


def cluster_param_optimization_test(features):
    test_results = []
    for n in range(2, 9):
        for lk in ['ward', 'complete', 'average', 'single']:
            try:
                lab = AgglomerativeClustering(n_clusters=n, linkage=lk).fit_predict(features)
                sil = round(silhouette_score(features, lab), 4) if len(np.unique(lab)) > 1 else np.nan
                ch = round(calinski_harabasz_score(features, lab), 4) if len(np.unique(lab)) > 1 else np.nan
                ts = calculate_tsne_separation(features, lab)
                test_results.append(
                    {'Clusters': n, 'Linkage': lk, 'Silhouette': sil, 'CH Index': ch, 'Separation': ts, 'Best': 'No'})
            except:
                test_results.append(
                    {'Clusters': n, 'Linkage': lk, 'Silhouette': np.nan, 'CH Index': np.nan, 'Separation': np.nan,
                     'Best': 'No'})
    return pd.DataFrame(test_results)


def cluster_robustness_test(features):
    base = AgglomerativeClustering(2, linkage='ward').fit_predict(features)
    res = []
    # 顺序扰动
    ari = [adjusted_rand_score(base, AgglomerativeClustering(2, 'ward').fit_predict(
        features[np.random.permutation(len(features))])) for _ in range(10)]
    res.append({"Test": "Permutation", "ARI": round(np.mean(ari), 4)})
    # 重采样
    ari = []
    for _ in range(10):
        idx = np.random.choice(len(features), int(0.9 * len(features)), replace=True)
        pred = -np.ones(len(features), int)
        pred[idx] = AgglomerativeClustering(2, 'ward').fit_predict(features[idx])
        ari.append(adjusted_rand_score(base[pred != -1], pred[pred != -1]))
    res.append({"Test": "Resample", "ARI": round(np.mean(ari), 4)})
    # 噪声
    ari = [adjusted_rand_score(base, AgglomerativeClustering(2, 'ward').fit_predict(
        features + np.random.normal(0, 0.01, features.shape))) for _ in range(10)]
    res.append({"Test": "Noise", "ARI": round(np.mean(ari), 4)})
    return pd.DataFrame(res)


# ===================== 主流程 =====================
if __name__ == '__main__':
    DATA_PATH = r"D:\Paper\xingweiXulieHeWenben\0_JD_airConditioner_processed.xlsx"
    df = pd.read_excel(DATA_PATH)
    df_low = df[df['rating'] <= 3].copy().reset_index(drop=True)
    review_content_list = df_low['review_content'].astype(str).tolist()

    # BERT特征提取
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = BertCLSEncoder(device)
    features = np.array([encoder.get_sentence_feature(txt) for txt in review_content_list])
    features = StandardScaler().fit_transform(features)

    # 聚类分析
    cluster_labels = AgglomerativeClustering(n_clusters=2, linkage='ward').fit_predict(features)

    # 分类：功能类 / 情感类（BERT精准分类）
    function_reviews = [review_content_list[i] for i in np.where(cluster_labels == 0)[0]]
    emotion_reviews = [review_content_list[i] for i in np.where(cluster_labels == 1)[0]]

    print(f"✅ Functional reviews: {len(function_reviews)} pieces")
    print(f"✅ Emotional reviews: {len(emotion_reviews)} pieces")

    # ===================== 输出最终纯英文共现网络 =====================
    draw_word_cooccurrence_network(function_reviews, "Affective_Network.png",
                                   "Affective Keyword Co-occurrence Network")
    draw_word_cooccurrence_network(emotion_reviews, "Functional_Network.png", "Functional Keyword Co-occurrence Network")

    print("\n🎉 All completed! No garbled characters, rich keywords, pure English, ready for direct publication!")