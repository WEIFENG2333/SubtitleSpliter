import hashlib
import json
import os
import re
import time
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import openai
from dotenv import load_dotenv

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 加载.env文件
load_dotenv()

# 使用环境变量
os.environ['OPENAI_BASE_URL'] = os.getenv('OPENAI_BASE_URL')
os.environ["OPENAI_API_KEY"] = os.getenv('OPENAI_API_KEY')

# 性能优化常量
MODEL = "gpt-4o-mini"
CACHE_DIR = "cache"
CACHE_EXPIRE_DAYS = 7  # 缓存过期时间（天）
MAX_CACHE_SIZE = 1000  # 最大缓存文件数
REQUEST_TIMEOUT = 30  # 请求超时时间（秒）
MAX_RETRIES = 3  # 最大重试次数
RETRY_DELAY = 1  # 重试延迟（秒）

# 初始化OpenAI客户端
client = openai.OpenAI(timeout=REQUEST_TIMEOUT)

# 性能统计
cache_stats = {
    "hits": 0,
    "misses": 0,
    "errors": 0
}

# 系统提示信息
SYSTEM_PROMPT = """
你是一名字幕断句修复专家，擅长将没有断句的文本，进行断句成一句句文本，断句文本之间用<br>隔开。

要求：
1. 对于中文每个断句文本总字数不超过12；对于英文每个断句单词(word)总数目不超过12。
2. 不按照完整的句子断句，只需按照语义进行分割，例如在"而"、"的"、"在"、"和"、"so"、"but"等词或者语气词后进行断句。
3. 不要修改原句的任何内容，也不要添加任何内容，你只需要每个断句文本之间添加<br>隔开。
4. 直接返回断句后的文本，不要返回任何其他说明内容。

输入：
大家好今天我们带来的3d创意设计作品是禁制演示器我是来自中山大学附属中学的方若涵我是陈欣然我们这一次作品介绍分为三个部分第一个部分提出问题第二个部分解决方案第三个部分作品介绍当我们学习进制的时候难以掌握老师教学 也比较抽象那有没有一种教具或演示器可以将进制的原理形象生动地展现出来
输出：
大家好<br>今天我们带来的<br>3d创意设计作品是禁制演示器<br>我是来自中山大学附属中学的方若涵<br>我是陈欣然<br>我们这一次作品介绍分为三个部分<br>第一个部分提出问题<br>第二个部分解决方案<br>第三个部分作品介绍<br>当我们学习进制的时候难以掌握<br>老师教学也比较抽象<br>那有没有一种教具或演示器<br>可以将进制的原理形象生动地展现出来


输入：
the upgraded claude sonnet is now available for all users developers can build with the computer use beta on the anthropic api amazon bedrock and google cloud’s vertex ai the new claude haiku will be released later this month
输出：
the upgraded claude sonnet is now available for all users<br>developers can build with the computer use beta<br>on the anthropic api amazon bedrock and google cloud’s vertex ai<br>the new claude haiku will be released later this month
"""

def cleanup_cache() -> None:
    """
    清理过期缓存文件
    """
    try:
        cache_files = [f for f in os.listdir(CACHE_DIR) if f.endswith('.json')]
        
        # 如果缓存文件数量超过限制，删除最旧的文件
        if len(cache_files) > MAX_CACHE_SIZE:
            cache_files.sort(key=lambda f: os.path.getmtime(os.path.join(CACHE_DIR, f)))
            files_to_delete = cache_files[:len(cache_files) - MAX_CACHE_SIZE]
            
            for file_to_delete in files_to_delete:
                try:
                    os.remove(os.path.join(CACHE_DIR, file_to_delete))
                    logger.info(f"[+] 删除过期缓存文件: {file_to_delete}")
                except Exception as e:
                    logger.warning(f"[!] 删除缓存文件失败: {e}")
        
        # 清理过期文件
        current_time = datetime.now()
        for cache_file in cache_files:
            file_path = os.path.join(CACHE_DIR, cache_file)
            try:
                file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
                if current_time - file_time > timedelta(days=CACHE_EXPIRE_DAYS):
                    os.remove(file_path)
                    logger.info(f"[+] 删除过期缓存文件: {cache_file}")
            except Exception as e:
                logger.warning(f"[!] 检查缓存文件过期失败: {e}")
                
    except Exception as e:
        logger.warning(f"[!] 缓存清理失败: {e}")

def get_cache_key(text: str, model: str) -> str:
    """
    生成缓存键值
    """
    return hashlib.md5(f"{text}_{model}".encode()).hexdigest()

def get_cache(text: str, model: str) -> Optional[List[str]]:
    """
    从缓存中获取断句结果（带过期检查）
    """
    cache_key = get_cache_key(text, model)
    cache_file = os.path.join(CACHE_DIR, f"{cache_key}.json")
    
    if not os.path.exists(cache_file):
        cache_stats["misses"] += 1
        return None
    
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            # 检查是否包含时间戳信息
            if isinstance(data, dict) and "timestamp" in data:
                timestamp = datetime.fromisoformat(data["timestamp"])
                if datetime.now() - timestamp > timedelta(days=CACHE_EXPIRE_DAYS):
                    os.remove(cache_file)
                    cache_stats["misses"] += 1
                    return None
                result = data["result"]
            else:
                # 兼容旧格式
                result = data
            
            cache_stats["hits"] += 1
            logger.info(f"[+] 缓存命中: {cache_key}")
            return result
            
    except (IOError, json.JSONDecodeError) as e:
        logger.warning(f"[!] 缓存读取失败: {e}")
        cache_stats["misses"] += 1
        
    return None

def set_cache(text: str, model: str, result: List[str]) -> None:
    """
    将断句结果设置到缓存中（带时间戳）
    """
    try:
        # 清理过期缓存
        cleanup_cache()
        
        cache_key = get_cache_key(text, model)
        cache_file = os.path.join(CACHE_DIR, f"{cache_key}.json")
        os.makedirs(CACHE_DIR, exist_ok=True)
        
        # 添加时间戳信息
        cache_data = {
            "result": result,
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "text_hash": hashlib.md5(text.encode()).hexdigest()
        }
        
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache_data, f, ensure_ascii=False)
            
    except Exception as e:
        logger.warning(f"[!] 缓存设置失败: {e}")

def get_cache_stats() -> Dict[str, int]:
    """
    获取缓存统计信息
    """
    return cache_stats.copy()

def split_by_llm(text: str, use_cache: bool = False) -> List[str]:
    """
    使用LLM进行文本断句（带重试机制和性能优化）
    """
    if use_cache:
        cached_result = get_cache(text, MODEL)
        if cached_result:
            logger.info(f"[+] 从缓存中获取结果: {len(cached_result)}句")
            return cached_result

    prompt = f"请你对下面句子使用<br>进行分割：\n{text}"

    # 重试机制
    for attempt in range(MAX_RETRIES):
        try:
            logger.info(f"[+] 请求LLM进行断句 (尝试 {attempt + 1}/{MAX_RETRIES})")
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                timeout=REQUEST_TIMEOUT
            )
            result = response.choices[0].message.content
            # 清理结果中的多余换行符
            result = re.sub(r'\n+', '', result)
            split_result = [segment.strip() for segment in result.split("<br>") if segment.strip()]
            
            if use_cache:
                set_cache(text, MODEL, split_result)
            
            logger.info(f"[+] LLM断句完成，共{len(split_result)}句")
            return split_result
            
        except Exception as e:
            logger.warning(f"[!] 请求LLM失败 (尝试 {attempt + 1}/{MAX_RETRIES}): {e}")
            if attempt < MAX_RETRIES - 1:
                wait_time = RETRY_DELAY * (2 ** attempt)  # 指数退避
                logger.info(f"[+] 等待 {wait_time} 秒后重试...")
                time.sleep(wait_time)
    
    cache_stats["errors"] += 1
    logger.error(f"[!] LLM断句失败，已重试{MAX_RETRIES}次")
    return []

def batch_split_by_llm(texts: List[str], use_cache: bool = False) -> List[List[str]]:
    """
    批量处理多个文本的断句
    """
    results = []
    for i, text in enumerate(texts):
        logger.info(f"[+] 处理第 {i+1}/{len(texts)} 个文本")
        result = split_by_llm(text, use_cache)
        results.append(result)
    
    # 打印批量处理统计
    if use_cache:
        stats = get_cache_stats()
        hit_rate = stats["hits"] / (stats["hits"] + stats["misses"]) * 100 if (stats["hits"] + stats["misses"]) > 0 else 0
        logger.info(f"[+] 批量处理完成，缓存命中率: {hit_rate:.1f}%")
    
    return results

if __name__ == "__main__":
    sample_text = (
        "大家好我叫杨玉溪来自有着良好音乐氛围的福建厦门自记事起我眼中的世界就是朦胧的童话书是各色杂乱的线条电视机是颜色各异的雪花小伙伴是只听其声不便骑行的马赛克后来我才知道这是一种眼底黄斑疾病虽不至于失明但终身无法治愈"
    )
    sentences = split_by_llm(sample_text, use_cache=True)
    print(sentences)
