"""
RAG检索增强模块
用于方案C的知识库检索

功能：
- FAISS向量检索
- 知识库索引构建
- 不确定性表达
"""

import os
import json
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("Warning: faiss not available, using simple retriever")

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except ImportError:
    SBERT_AVAILABLE = False
    print("Warning: sentence-transformers not available")


@dataclass
class RetrievedDocument:
    """检索到的文档"""
    content: str
    score: float
    metadata: Dict[str, Any]
    source: str


class SimpleEmbedder:
    """
    简单的文本嵌入器（备用方案）
    当sentence-transformers不可用时使用
    """
    
    def __init__(self, dim: int = 384):
        self.dim = dim
        # 使用简单的随机投影作为嵌入
        self.projection = None
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """编码文本为向量"""
        # 简单的词频嵌入
        embeddings = []
        for text in texts:
            # 使用文本的哈希值生成伪随机向量
            np.random.seed(hash(text) % (2**32))
            vec = np.random.randn(self.dim).astype(np.float32)
            vec = vec / np.linalg.norm(vec)
            embeddings.append(vec)
        return np.array(embeddings)


class RAGRetriever:
    """
    RAG检索器
    
    支持：
    - FAISS高效检索
    - 基于余弦相似度的简单检索
    - 知识库索引构建
    """
    
    def __init__(
        self,
        knowledge_base_path: str,
        embedding_model: str = "text2vec-base-chinese",
        index_path: Optional[str] = None,
        max_retrieved_docs: int = 3
    ):
        """
        Args:
            knowledge_base_path: 知识库目录路径
            embedding_model: 嵌入模型名称
            index_path: FAISS索引保存路径
            max_retrieved_docs: 最大检索文档数
        """
        self.knowledge_base_path = Path(knowledge_base_path)
        self.index_path = Path(index_path) if index_path else self.knowledge_base_path / "faiss_index"
        self.max_retrieved_docs = max_retrieved_docs
        
        # 初始化嵌入器
        if SBERT_AVAILABLE:
            try:
                self.embedder = SentenceTransformer(embedding_model)
                self.embedding_dim = self.embedder.get_sentence_embedding_dimension()
            except Exception as e:
                print(f"Warning: Failed to load {embedding_model}, using simple embedder")
                self.embedder = SimpleEmbedder()
                self.embedding_dim = 384
        else:
            self.embedder = SimpleEmbedder()
            self.embedding_dim = 384
        
        # 知识库
        self.documents: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index: Optional[Any] = None
        
        # 加载或构建索引
        self._load_or_build_index()
    
    def _load_or_build_index(self):
        """加载或构建索引"""
        # 尝试加载已有索引
        if self._load_index():
            print(f"✓ 已加载FAISS索引，包含 {len(self.documents)} 个文档")
            return
        
        # 构建新索引
        self._build_index_from_knowledge_base()
    
    def _load_index(self) -> bool:
        """加载已有索引"""
        if not self.index_path.exists():
            return False
        
        try:
            # 加载FAISS索引
            if FAISS_AVAILABLE:
                index_file = self.index_path / "index.faiss"
                if index_file.exists():
                    self.index = faiss.read_index(str(index_file))
            
            # 加载文档
            docs_file = self.index_path / "documents.json"
            if docs_file.exists():
                with open(docs_file, 'r', encoding='utf-8') as f:
                    self.documents = json.load(f)
            
            # 加载嵌入
            emb_file = self.index_path / "embeddings.npy"
            if emb_file.exists():
                self.embeddings = np.load(str(emb_file))
            
            return len(self.documents) > 0
            
        except Exception as e:
            print(f"加载索引失败: {e}")
            return False
    
    def _build_index_from_knowledge_base(self):
        """从知识库构建索引"""
        print("正在构建知识库索引...")
        
        # 收集所有文档
        self.documents = []
        
        # 遍历知识库目录
        for root, dirs, files in os.walk(self.knowledge_base_path):
            for file in files:
                if file.endswith(('.md', '.txt', '.json')):
                    file_path = Path(root) / file
                    try:
                        content = self._read_document(file_path)
                        if content:
                            self.documents.append({
                                'content': content,
                                'source': str(file_path),
                                'metadata': {
                                    'filename': file,
                                    'type': file.split('.')[-1]
                                }
                            })
                    except Exception as e:
                        print(f"读取文件失败 {file_path}: {e}")
        
        if not self.documents:
            print("警告: 知识库为空")
            return
        
        print(f"收集到 {len(self.documents)} 个文档")
        
        # 生成嵌入
        texts = [doc['content'] for doc in self.documents]
        self.embeddings = self.embedder.encode(texts)
        
        # 构建FAISS索引
        if FAISS_AVAILABLE:
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.index.add(self.embeddings)
            print(f"✓ FAISS索引构建完成")
        
        # 保存索引
        self._save_index()
    
    def _read_document(self, file_path: Path) -> Optional[str]:
        """读取文档内容"""
        if file_path.suffix == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    # 尝试提取主要内容
                    for key in ['content', 'text', 'body']:
                        if key in data:
                            return data[key]
                    return json.dumps(data, ensure_ascii=False)
                elif isinstance(data, list):
                    return '\n'.join(str(item) for item in data)
        else:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        return None
    
    def _save_index(self):
        """保存索引"""
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        try:
            # 保存FAISS索引
            if FAISS_AVAILABLE and self.index is not None:
                faiss.write_index(self.index, str(self.index_path / "index.faiss"))
            
            # 保存文档
            with open(self.index_path / "documents.json", 'w', encoding='utf-8') as f:
                json.dump(self.documents, f, ensure_ascii=False, indent=2)
            
            # 保存嵌入
            if self.embeddings is not None:
                np.save(str(self.index_path / "embeddings.npy"), self.embeddings)
            
            print(f"✓ 索引已保存到 {self.index_path}")
            
        except Exception as e:
            print(f"保存索引失败: {e}")
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        return_score: bool = False
    ) -> Tuple[List[RetrievedDocument], Optional[float]]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回文档数量
            return_score: 是否返回最高相似度分数
            
        Returns:
            检索到的文档列表和最高相似度分数
        """
        top_k = top_k or self.max_retrieved_docs
        
        if not self.documents or self.embeddings is None:
            if return_score:
                return [], 0.0
            return [], None
        
        # 编码查询
        query_embedding = self.embedder.encode([query])[0]
        query_embedding = query_embedding.reshape(1, -1)
        
        # 检索
        if FAISS_AVAILABLE and self.index is not None:
            scores, indices = self.index.search(query_embedding, top_k)
            scores = scores[0]
            indices = indices[0]
        else:
            # 简单余弦相似度
            similarities = np.dot(self.embeddings, query_embedding.T).flatten()
            indices = np.argsort(similarities)[::-1][:top_k]
            scores = similarities[indices]
        
        # 构建结果
        results = []
        max_score = 0.0
        for score, idx in zip(scores, indices):
            if idx < len(self.documents):
                doc = self.documents[idx]
                results.append(RetrievedDocument(
                    content=doc['content'],
                    score=float(score),
                    metadata=doc.get('metadata', {}),
                    source=doc['source']
                ))
                max_score = max(max_score, float(score))
        
        if return_score:
            return results, max_score
        return results, None
    
    def get_context_for_query(
        self,
        query: str,
        max_length: int = 2000
    ) -> str:
        """
        获取查询的上下文
        
        Args:
            query: 查询文本
            max_length: 最大上下文长度
            
        Returns:
            拼接的上下文文本
        """
        docs, _ = self.retrieve(query, top_k=self.max_retrieved_docs)
        
        context_parts = []
        current_length = 0
        
        for doc in docs:
            content = doc.content[:max_length - current_length]
            if current_length + len(content) > max_length:
                break
            context_parts.append(f"[参考资料]\n{content}\n")
            current_length += len(content)
        
        return "\n".join(context_parts)


class UncertaintyHandler:
    """
    不确定性处理器
    
    根据置信度分级输出：
    - 高置信度：正常输出
    - 中置信度：添加警示
    - 低置信度：触发不确定性声明
    """
    
    def __init__(
        self,
        detection_threshold: float = 0.3,
        retrieval_threshold: float = 0.6
    ):
        """
        Args:
            detection_threshold: 检测置信度阈值
            retrieval_threshold: 检索相似度阈值
        """
        self.detection_threshold = detection_threshold
        self.retrieval_threshold = retrieval_threshold
    
    def determine_confidence(
        self,
        det_score: float,
        retrieval_score: float
    ) -> str:
        """
        确定置信度级别
        
        Args:
            det_score: 检测置信度
            retrieval_score: 检索相似度
            
        Returns:
            置信度级别：'high', 'medium', 'low'
        """
        if det_score >= self.detection_threshold and retrieval_score >= self.retrieval_threshold:
            return 'high'
        elif det_score >= self.detection_threshold * 0.5:
            return 'medium'
        else:
            return 'low'
    
    def format_output(
        self,
        report: str,
        confidence: str
    ) -> Dict[str, Any]:
        """
        格式化输出
        
        Args:
            report: 原始报告
            confidence: 置信度级别
            
        Returns:
            格式化后的输出
        """
        result = {
            'report': report,
            'confidence': confidence,
            'flag': None
        }
        
        if confidence == 'medium':
            disclaimer = "\n\n⚠️ 注意：本报告置信度较低，建议结合临床体征进行综合判断。"
            result['report'] = report + disclaimer
            result['flag'] = 'low_confidence'
            
        elif confidence == 'low':
            ood_report = (
                "当前影像特征与训练分布存在较大差异，模型置信度不足以支撑自动诊断。\n"
                "建议：① 请高年资医生人工阅片；② 结合患者病史和其他检查综合判断。"
            )
            result['report'] = ood_report
            result['flag'] = 'out_of_distribution'
        
        return result


def generate_with_uncertainty(
    model,
    rag_retriever: RAGRetriever,
    image: torch.Tensor,
    query: str,
    det_threshold: float = 0.3,
    retrieval_threshold: float = 0.6
) -> Dict[str, Any]:
    """
    带不确定性表达的RAG推理
    
    Args:
        model: 模型
        rag_retriever: RAG检索器
        image: 输入图像
        query: 查询文本
        det_threshold: 检测阈值
        retrieval_threshold: 检索阈值
        
    Returns:
        输出结果字典
    """
    # Step 1: 检测置信度
    if hasattr(model, 'detect'):
        det_results = model.detect(image)
        # 获取最高检测分数
        det_score = 0.0
        for lesion_type in ['fracture', 'hemorrhage']:
            if lesion_type in det_results:
                scores = det_results[lesion_type].get('scores', torch.tensor([0]))
                if isinstance(scores, torch.Tensor):
                    det_score = max(det_score, scores.max().item())
                else:
                    det_score = max(det_score, max(scores))
    else:
        det_score = 1.0  # 如果没有检测头，假设高置信
    
    # Step 2: 检索知识库
    retrieved_docs, retrieval_score = rag_retriever.retrieve(query, return_score=True)
    if retrieval_score is None:
        retrieval_score = 0.5
    
    # Step 3: 获取上下文
    context = rag_retriever.get_context_for_query(query) if retrieved_docs else ""
    
    # Step 4: 生成报告
    if hasattr(model, 'generate'):
        report = model.generate(image, query)
    else:
        report = "模型生成功能不可用"
    
    # Step 5: 处理不确定性
    handler = UncertaintyHandler(det_threshold, retrieval_threshold)
    confidence = handler.determine_confidence(det_score, retrieval_score)
    
    result = handler.format_output(report, confidence)
    result['det_score'] = det_score
    result['retrieval_score'] = retrieval_score
    result['retrieved_context'] = context
    
    return result


def build_knowledge_base(
    kb_dir: str,
    output_dir: str,
    embedding_model: str = "text2vec-base-chinese"
) -> None:
    """
    构建知识库索引
    
    Args:
        kb_dir: 知识库源目录
        output_dir: 索引输出目录
        embedding_model: 嵌入模型名称
    """
    retriever = RAGRetriever(
        knowledge_base_path=kb_dir,
        embedding_model=embedding_model,
        index_path=output_dir
    )
    
    print(f"知识库索引构建完成，共 {len(retriever.documents)} 个文档")


# 示例：创建超声诊断知识库
def create_sample_knowledge_base(output_dir: str) -> None:
    """创建示例超声诊断知识库"""
    kb_path = Path(output_dir) / "knowledge_base" / "guidelines"
    kb_path.mkdir(parents=True, exist_ok=True)
    
    # 骨折诊断指南
    fracture_content = """# 骨折超声诊断标准

## 超声表现
- 皮质连续性中断：骨折线表现为高回声线中断
- 骨折线宽度：通常1-3像素
- 周围血肿：急性期可见低回声区

## 鉴别诊断
- 需与声影伪影区分：声影随探头角度变化，骨折线位置固定
- 需与骨化中心区分：骨化中心为生理性结构

## 诊断建议
- 确诊需结合X线检查
- 注意评估周围软组织损伤
"""
    
    with open(kb_path / "fracture_diagnosis.md", 'w', encoding='utf-8') as f:
        f.write(fracture_content)
    
    # 出血诊断指南
    hemorrhage_content = """# 出血超声诊断标准

## 超声表现
- 急性期：高回声或等回声区
- 亚急性期：低回声区
- 慢性期：无回声区，可有分隔

## 鉴别诊断
- 需与囊肿区分：囊肿壁薄、内部均匀
- 需与肿瘤区分：肿瘤有实性成分

## 诊断建议
- 动态观察血肿变化
- 注意评估出血量
"""
    
    with open(kb_path / "hemorrhage_diagnosis.md", 'w', encoding='utf-8') as f:
        f.write(hemorrhage_content)
    
    print(f"示例知识库已创建于 {kb_path}")