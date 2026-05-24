#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
首板晋级预测模型主程序 - LightGBM版本
支持多种机器学习模型，支持定时训练和预测任务

主要功能：
1. 定时训练模型（每月第一个周六的14:00）
2. 每日定时预测（交易日20:55）
3. 手动训练/预测模式
4. 微信推送结果

新增功能：
1. 模型切换：从XGBoost切换到LightGBM模型
2. 时间调整：每月训练时间调整为每月第一个周六的14:00
3. 时间调整：每日预测时间调整为交易日20:55
4. 多进程支持：显著提升数据处理速度，充分利用多核CPU
5. 特征选择策略配置：支持多种特征选择策略，可控制特征数量
6. 参数传递机制：将主程序配置参数传递给模型模块

重要更新：
1. 【模型切换】将CURRENT_MODEL_TYPE从'xgboost'改为'lightgbm'
2. 【时间调整】将每月训练时间调整为每月第一个周六的14:00
3. 【时间调整】将每日预测时间调整为交易日20:55
4. 【多进程优化】添加多进程配置，默认使用CPU核心数减3的进程数
5. 【特征选择优化】添加特征选择策略配置，解决特征数量不足问题

配置参数传递流程：
主程序Config → ModelManager → 模型模块train_model → 模型训练方法

LightGBM优势说明：
1. 更快的训练速度和更高的效率
2. 更低的内存消耗
3. 更好的准确性（在某些数据集上）
4. 支持GPU学习（未来扩展）
5. 支持并行和分布式学习
6. 能够处理大规模数据
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
import schedule  # 定时任务库
import time
import threading
from pathlib import Path
import warnings
import traceback
from wxpusher import WxPusher  # 微信推送
warnings.filterwarnings('ignore')

# ========== 第一步：定义基础函数（必须在Config类之前） ==========
def log_message(message, level="INFO"):
    """
    记录日志信息到控制台和文件
    日志文件按月份分割：first_board_YYYYMM.log
    
    参数：
        message: 日志消息内容
        level: 日志级别（INFO, WARNING, ERROR等）
    
    返回：
        格式化后的日志消息
    """
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log_msg = f"[{timestamp}] [{level}] {message}"
    print(log_msg)
    
    # 保存到日志文件（如果目录存在）
    try:
        logs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        if not os.path.exists(logs_dir):
            os.makedirs(logs_dir, exist_ok=True)
        log_file = os.path.join(logs_dir, f"first_board_{datetime.now().strftime('%Y%m')}.log")
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(log_msg + "\n")
    except:
        pass
    
    return log_msg

def create_directory_if_not_exists(directory):
    """
    创建目录（如果不存在）
    
    参数：
        directory: 目录路径
    """
    if not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

# ========== 第二步：设置路径并输出调试信息 ==========
# 获取当前文件的绝对路径
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)

# 获取上上一级目录（main.py的上上一级目录）
parent_dir = os.path.dirname(current_dir)  # 上一级
grandparent_dir = os.path.dirname(parent_dir)  # 上上一级

log_message(f"当前工作目录: {os.getcwd()}", "INFO")
log_message(f"当前文件目录: {current_dir}", "INFO")
log_message(f"上一级目录: {parent_dir}", "INFO")
log_message(f"上上一级目录: {grandparent_dir}", "INFO")

# 定义各种路径
# 数据目录：上上一级目录下的data/input
DATA_DIR = os.path.join(grandparent_dir, "data", "input")
# 模型模块目录：当前目录下的models
MODULES_DIR = os.path.join(current_dir, "models")
# 保存模型的目录：当前目录下的saved_models
MODEL_SAVE_DIR = os.path.join(current_dir, "saved_models")
# 预测结果目录：当前目录下的predictions
PREDICTIONS_DIR = os.path.join(current_dir, "predictions")
# 日志目录：当前目录下的logs
LOGS_DIR = os.path.join(current_dir, "logs")

# 添加模块搜索路径
sys.path.append(current_dir)
sys.path.append(MODULES_DIR)

log_message(f"数据目录: {DATA_DIR}", "INFO")
log_message(f"数据目录是否存在: {os.path.exists(DATA_DIR)}", "INFO")
log_message(f"模块目录: {MODULES_DIR}", "INFO")
log_message(f"模块目录是否存在: {os.path.exists(MODULES_DIR)}", "INFO")

# 检查模块目录内容
if os.path.exists(MODULES_DIR):
    log_message(f"模块目录内容: {os.listdir(MODULES_DIR)}", "INFO")

# 检查数据目录内容（只显示前5个文件）
if os.path.exists(DATA_DIR):
    files = os.listdir(DATA_DIR)
    csv_files = [f for f in files if f.endswith('.csv')]
    log_message(f"数据目录中有 {len(csv_files)} 个CSV文件", "INFO")
    if csv_files:
        log_message(f"前5个CSV文件: {csv_files[:5]}", "INFO")

# ============================================================================
# 配置参数
# ============================================================================
class Config:
    """
    系统配置类 - LightGBM版本
    包含路径、模型参数、运行模式、定时任务等所有配置
    
    新增配置说明：
    1. 模型切换：使用LightGBM替代XGBoost，提升训练速度和效率
    2. 时间调整：每月训练时间调整为14:00，每日预测时间调整为20:55
    3. 多进程配置：用于加速数据处理，充分利用多核CPU
    4. 特征选择配置：控制特征选择策略和保留比例
    5. 其他优化配置：提升模型性能和稳定性
    
    参数传递流程：
    主程序Config → ModelManager → 模型模块 → 具体训练方法
    
    LightGBM优势：
    1. 更快的训练速度和更高的效率
    2. 更低的内存消耗
    3. 更好的准确性（在某些数据集上）
    4. 支持GPU学习（未来扩展）
    5. 支持并行和分布式学习
    6. 能够处理大规模数据
    """
    
    # ========== 路径配置 ==========
    BASE_DIR = current_dir
    DATA_DIR = DATA_DIR
    MODULES_DIR = MODULES_DIR
    MODEL_SAVE_DIR = MODEL_SAVE_DIR
    PREDICTION_RESULTS_DIR = PREDICTIONS_DIR
    LOGS_DIR = LOGS_DIR
    
    # ========== 模型配置 ==========
    CURRENT_MODEL_TYPE = "lightgbm"  # 当前使用的模型类型，已从xgboost改为lightgbm
    MODEL_RETENTION_DAYS = 30  # 模型保留天数，超过此天数的旧模型会被备份
    
    # ========== 特征参数 ==========
    FEATURE_LOOKBACK = 60  # 特征回溯天数，用于特征提取
    MIN_DATA_LENGTH = 100  # 最小数据长度要求
    
    # ========== 特征选择配置（新增）==========
    # 特征选择策略，用于控制从特征中选择多少特征
    # 可选值：
    #   "mean": 选择重要性超过平均值的特征（原策略）
    #   "median": 选择重要性超过中位数的特征
    #   "top_k": 选择最重要的k个特征（推荐）
    #   "percentile": 选择重要性在某个百分位以上的特征
    FEATURE_SELECTION_STRATEGY = "top_k"
    
    # 特征保留比例，当使用"top_k"策略时有效
    # 范围：0-1，例如0.7表示保留70%的特征
    FEATURE_RETENTION_RATIO = 0.9
    
    # ========== 运行模式 ==========
    RUN_MODE = "schedule"  # schedule: 定时任务模式, manual: 手动模式
    
    # ========== 定时任务配置 ==========
    PREDICTION_TIME = "20:55"  # 每日预测时间（交易日20:55，已从20:50调整）
    TRAINING_TIME = "14:00"    # 每月训练时间（每月第一个周六的14:00，已从10:00调整）
    TRAINING_DAY = 6           # 周六 = 6, 周日 = 7, 周一 = 1, ..., 周五 = 5
    
    # ========== 微信推送配置 ==========
    WXPUSHER_ENABLED = True  # 是否启用微信推送
    
    # ========== 性能配置 ==========
    MAX_STOCKS_TO_PROCESS = 0  # 0表示无限制，处理所有股票
    MAX_TRAINING_SAMPLES_PER_STOCK = 100  # 每支股票最大训练样本数
    
    # ========== 多进程配置（新增）==========
    ENABLE_MULTIPROCESSING = True  # 是否启用多进程处理
    MULTIPROCESS_WORKERS = None    # 多进程工作进程数，None表示自动计算（CPU核心数减3）
    MULTIPROCESS_BATCH_SIZE = 100  # 多进程批处理大小
    
    # ========== 调试配置 ==========
    DEBUG_MODE = False  # 调试模式
    SAVE_TRAINING_DATA = True  # 是否保存训练数据
    SAVE_PREDICTION_DETAILS = True  # 是否保存预测详细信息
    
    
# 初始化配置
config = Config()

# ============================================================================
# 工具函数（续）
# ============================================================================
def setup_directories():
    """
    创建必要的目录结构
    
    创建以下目录：
    1. 模型保存目录
    2. 预测结果目录
    3. 日志目录
    4. 模型备份目录
    5. 预测详情目录
    """
    dirs = [
        config.MODEL_SAVE_DIR,
        config.PREDICTION_RESULTS_DIR,
        config.LOGS_DIR,
        os.path.join(config.MODEL_SAVE_DIR, "backups"),  # 模型备份目录
        os.path.join(config.PREDICTION_RESULTS_DIR, "details")  # 预测详情目录
    ]
    
    for dir_path in dirs:
        create_directory_if_not_exists(dir_path)
    
    log_message("所有必要目录已创建", "INFO")

def get_stock_codes():
    """
    从文件名提取股票代码列表
    
    返回：
        股票代码列表
    """
    codes = []
    if not os.path.exists(config.DATA_DIR):
        log_message(f"数据目录不存在: {config.DATA_DIR}", "ERROR")
        return codes
    
    try:
        files = os.listdir(config.DATA_DIR)
        csv_files = [f for f in files if f.endswith('.csv')]
        
        for filename in csv_files:
            stock_code = filename.replace('.csv', '')
            codes.append(stock_code)
        
        log_message(f"从目录中找到 {len(codes)} 支股票", "INFO")
    except Exception as e:
        log_message(f"读取数据目录失败: {str(e)}", "ERROR")
    
    return codes

def get_available_models():
    """
    获取可用的模型列表（通过扫描models目录）
    
    返回：
        可用模型名称列表
    """
    available_models = []
    
    if os.path.exists(config.MODULES_DIR):
        for file in os.listdir(config.MODULES_DIR):
            # 查找模型文件（以_model.py结尾）
            if file.endswith('_model.py') and file != '__init__.py' and file != 'base_model.py':
                model_name = file.replace('_model.py', '')
                available_models.append(model_name)
    
    log_message(f"可用的模型: {available_models}", "INFO")
    return available_models

def load_model_module(model_type):
    """
    动态加载模型模块
    
    参数：
        model_type: 模型类型名称（如'lightgbm'）
    
    返回：
        加载的模块对象，或None（如果加载失败）
    """
    try:
        log_message(f"尝试加载模型模块: {model_type}", "INFO")
        
        # 使用importlib导入
        import importlib
        import importlib.util
        
        # 方案1：尝试作为常规模块导入
        try:
            module = importlib.import_module(f"{model_type}_model")
            log_message(f"成功导入模块: {model_type}_model", "INFO")
            return module
        except ImportError:
            log_message(f"常规导入失败，尝试从文件导入", "INFO")
        
        # 方案2：尝试从文件直接导入
        model_file = os.path.join(config.MODULES_DIR, f"{model_type}_model.py")
        if os.path.exists(model_file):
            try:
                # 使用spec加载模块
                spec = importlib.util.spec_from_file_location(
                    f"{model_type}_model", 
                    model_file
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                log_message(f"成功从文件加载模块: {model_file}", "INFO")
                return module
            except Exception as e:
                log_message(f"从文件加载模块失败: {str(e)}", "ERROR")
        else:
            log_message(f"模型文件不存在: {model_file}", "ERROR")
        
        # 方案3：尝试绝对路径导入
        try:
            # 将模块目录添加到sys.path
            if config.MODULES_DIR not in sys.path:
                sys.path.insert(0, config.MODULES_DIR)
            
            module = importlib.import_module(f"{model_type}_model")
            log_message(f"通过绝对路径导入成功", "INFO")
            return module
        except ImportError as e:
            log_message(f"绝对路径导入失败: {str(e)}", "ERROR")
        
        return None
        
    except Exception as e:
        log_message(f"无法加载模型模块 {model_type}: {str(e)}", "ERROR")
        log_message(f"完整错误信息: {traceback.format_exc()}", "ERROR")
        return None

def get_latest_model_path(model_type=None):
    """
    获取最新的模型文件路径
    
    查找规则：
    1. 先查找固定名称的模型文件（如lightgbm_model.pkl）
    2. 如果没有，查找带时间戳的模型文件（如lightgbm_model_20251216_203500.pkl）
    3. 返回最新的模型文件
    
    参数：
        model_type: 模型类型，None表示使用当前配置的模型类型
    
    返回：
        模型文件路径，或None（如果未找到）
    """
    if model_type is None:
        model_type = config.CURRENT_MODEL_TYPE
    
    # 首先检查默认的模型文件
    model_filename = f"{model_type}_model.pkl"
    model_path = os.path.join(config.MODEL_SAVE_DIR, model_filename)
    
    if os.path.exists(model_path):
        log_message(f"找到模型文件: {model_path}", "INFO")
        return model_path
    
    # 尝试查找带有时间戳的模型文件
    import glob
    pattern = os.path.join(config.MODEL_SAVE_DIR, f"{model_type}_model_*.pkl")
    model_files = glob.glob(pattern)
    
    if model_files:
        # 返回最新的模型文件（按修改时间）
        latest_file = max(model_files, key=os.path.getctime)
        log_message(f"找到最新模型文件: {latest_file}", "INFO")
        return latest_file
    
    log_message(f"未找到模型文件，请先训练模型", "WARNING")
    return None

def backup_old_models():
    """
    备份旧的模型文件（超过保留天数的模型）
    
    备份规则：
    1. 检查模型文件创建时间
    2. 如果超过MODEL_RETENTION_DAYS天，则移动到备份目录
    3. 备份文件按日期重命名
    """
    backup_dir = os.path.join(config.MODEL_SAVE_DIR, "backups")
    create_directory_if_not_exists(backup_dir)
    
    if not os.path.exists(config.MODEL_SAVE_DIR):
        return
    
    for model_file in os.listdir(config.MODEL_SAVE_DIR):
        if model_file.endswith('.pkl'):
            file_path = os.path.join(config.MODEL_SAVE_DIR, model_file)
            try:
                # 计算文件年龄（天数）
                file_age = (datetime.now() - datetime.fromtimestamp(os.path.getctime(file_path))).days
                
                if file_age > config.MODEL_RETENTION_DAYS:
                    # 备份旧模型
                    backup_path = os.path.join(backup_dir, f"{datetime.now().strftime('%Y%m%d')}_{model_file}")
                    import shutil
                    shutil.move(file_path, backup_path)
                    log_message(f"已备份旧模型文件: {model_file}", "INFO")
            except Exception as e:
                log_message(f"备份模型文件 {model_file} 失败: {str(e)}", "ERROR")

def is_training_day():
    """
    判断今天是否是训练日（每月第一个周六）
    
    返回：
        True如果是训练日，否则False
    """
    today = datetime.now()
    
    # 检查是否是周六
    if today.weekday() != 5:  # 周一=0, 周二=1, ..., 周五=4, 周六=5, 周日=6
        return False
    
    # 检查是否是第一个周六
    if today.day <= 7:
        log_message(f"今天是每月第一个周六，是训练日", "INFO")
        return True
    
    return False

def is_trading_day():
    """
    判断今天是否是交易日（准确的判断逻辑）
    通过检查股票数据文件的最后交易日来判断
    
    返回：
        True如果是交易日，否则False
    """
    log_message(f"\n【交易日校验】开始校验当前是否为交易日...", "INFO")
    
    # 1. 获取数据目录下的股票文件列表
    try:
        stock_files = [f for f in os.listdir(config.DATA_DIR) if f.endswith('.csv')]
        if not stock_files:
            error_msg = "数据目录下未找到任何股票CSV文件"
            log_message(f"【交易日校验】{error_msg}", "ERROR")
            return False
        
        # 2. 选择第一个股票文件进行检查
        sample_stock_file = os.path.join(config.DATA_DIR, stock_files[0])
        log_message(f"【交易日校验】使用基准股票文件：{stock_files[0]}", "INFO")
        
        # 3. 读取股票文件，获取最后交易日
        try:
            # 读取CSV文件
            stock_df = pd.read_csv(sample_stock_file, encoding='utf-8')
            
            # 检查文件是否为空
            if stock_df.empty:
                error_msg = "基准股票文件为空"
                log_message(f"【交易日校验】{error_msg}", "ERROR")
                return False
                
            # 确保有date列
            if 'date' not in stock_df.columns:
                error_msg = "基准股票文件缺少date列"
                log_message(f"【交易日校验】{error_msg}", "ERROR")
                return False
                
            # 获取最后一行（最新）的交易日
            last_trading_date_str = str(stock_df['date'].iloc[-1])
            log_message(f"【交易日校验】从数据文件获取的最新交易日：{last_trading_date_str}", "INFO")
            
            # 转换日期格式
            try:
                # 尝试多种日期格式
                if '-' in last_trading_date_str:
                    last_trading_date = datetime.strptime(last_trading_date_str, '%Y-%m-%d').date()
                else:
                    last_trading_date = datetime.strptime(last_trading_date_str, '%Y%m%d').date()
                    
            except Exception as e:
                error_msg = f"无法解析日期格式：{last_trading_date_str}，错误：{str(e)}"
                log_message(f"【交易日校验】{error_msg}", "ERROR")
                return False
                
            # 4. 获取当前日期
            today_date = date.today()
            log_message(f"【交易日校验】当前系统日期：{today_date}", "INFO")
            
            # 5. 判断逻辑：
            #    - 如果当前日期 > 最后交易日：说明是非交易日，不执行操作
            #    - 如果当前日期 = 最后交易日：说明是交易日，执行操作
            #    - 如果当前日期 < 最后交易日：不可能的情况，说明数据日期有误
            
            if today_date > last_trading_date:
                log_message(f"【交易日校验】当前日期({today_date}) > 最后交易日({last_trading_date})，判定为非交易日，不执行操作", "INFO")
                return False  # 注意：返回False，因为不是交易日
            elif today_date == last_trading_date:
                log_message(f"【交易日校验】当前日期({today_date}) = 最后交易日({last_trading_date})，判定为交易日，执行操作", "INFO")
                return True
            else:  # today_date < last_trading_date
                error_msg = f"数据日期异常：当前日期({today_date}) < 最后交易日({last_trading_date})"
                log_message(f"【交易日校验】{error_msg}", "ERROR")
                return False
                
        except Exception as e:
            error_msg = f"读取基准股票文件失败：{str(e)}"
            log_message(f"【交易日校验】{error_msg}", "ERROR")
            return False
            
    except Exception as e:
        error_msg = f"获取文件列表失败：{str(e)}"
        log_message(f"【交易日校验】{error_msg}", "ERROR")
        return False

# ============================================================================
# 模型管理器
# ============================================================================
class ModelManager:
    """
    模型管理器，负责模型的加载、训练和预测 - LightGBM版本
    
    主要功能：
    1. 初始化模型
    2. 训练模型
    3. 执行预测
    4. 保存和推送结果
    
    新增功能：
    1. 多进程支持：在训练和预测时启用多进程加速
    2. 特征选择策略传递：将主程序配置的特征选择参数传递给模型模块
    3. 参数管理：统一管理所有模型相关参数
    4. 支持LightGBM模型：已从XGBoost切换到LightGBM
    
    LightGBM优势：
    1. 更快的训练速度和更高的效率
    2. 更低的内存消耗
    3. 更好的准确性（在某些数据集上）
    4. 支持GPU学习（未来扩展）
    5. 支持并行和分布式学习
    6. 能够处理大规模数据
    """
    
    def __init__(self, model_type=None):
        """
        初始化模型管理器
        
        参数：
            model_type: 模型类型，None表示使用当前配置的模型类型
        """
        self.model = None
        self.model_type = model_type if model_type else config.CURRENT_MODEL_TYPE
        self.model_module = None
        self.model_loaded = False
        
    def initialize(self):
        """
        初始化模型管理器
        
        步骤：
        1. 加载模型模块
        2. 查找最新的模型文件
        3. 加载模型
        
        返回：
            True如果初始化成功，否则False
        """
        log_message(f"初始化模型管理器，使用模型: {self.model_type}", "INFO")
        
        # 加载模型模块
        self.model_module = load_model_module(self.model_type)
        if self.model_module is None:
            log_message(f"模型模块加载失败: {self.model_type}", "ERROR")
            return False
        
        # 获取最新的模型路径
        model_path = get_latest_model_path(self.model_type)
        
        if model_path and os.path.exists(model_path):
            try:
                # 从文件加载模型
                self.model = self.model_module.load_model(model_path)
                log_message(f"成功加载模型: {model_path}", "INFO")
                self.model_loaded = True
                return True
            except Exception as e:
                log_message(f"加载模型失败: {str(e)}", "ERROR")
                self.model = None
                self.model_loaded = False
        else:
            log_message("未找到现有模型，需要重新训练", "WARNING")
            self.model_loaded = False
        
        return self.model_loaded
    
    def train_model(self, force_retrain=False):
        """
        训练模型（支持多进程和特征选择策略）
        
        关键步骤：
        1. 检查模型是否需要重新训练
        2. 准备训练数据（启用多进程）
        3. 从配置中获取特征选择策略参数
        4. 传递所有参数到模型模块进行训练
        5. 保存训练好的模型
        
        参数：
            force_retrain: 是否强制重新训练（忽略模型年龄）
        
        返回：
            True如果训练成功，否则False
        """
        log_message("开始训练模型...", "INFO")
        
        # 检查是否需要强制重新训练
        model_path = get_latest_model_path(self.model_type)
        if not force_retrain and model_path and os.path.exists(model_path):
            # 检查模型年龄
            try:
                model_age = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(model_path))).days
                if model_age < 30:
                    log_message(f"模型较新（{model_age}天），跳过重新训练", "INFO")
                    return True
            except Exception as e:
                log_message(f"检查模型年龄失败: {str(e)}", "WARNING")
        
        # 确保模型模块已加载
        if self.model_module is None:
            self.model_module = load_model_module(self.model_type)
            if self.model_module is None:
                log_message("无法加载模型模块，训练失败", "ERROR")
                return False
        
        # 准备训练数据（启用多进程）
        try:
            log_message("准备训练数据（多进程模式）...", "INFO")
            
            # 【关键步骤1】传递多进程配置参数到模型模块的prepare_training_data函数
            # 注意：prepare_training_data函数需要支持这些参数
            X_train, y_train, X_test, y_test, feature_names, train_sample_info, test_sample_info = self.model_module.prepare_training_data(
                config.DATA_DIR, 
                lookback_days=config.FEATURE_LOOKBACK,
                max_samples_per_stock=config.MAX_TRAINING_SAMPLES_PER_STOCK,
                use_multiprocessing=config.ENABLE_MULTIPROCESSING,
                n_processes=config.MULTIPROCESS_WORKERS
            )
            
            if len(X_train) == 0 or len(y_train) == 0:
                log_message("训练数据为空，无法训练模型", "ERROR")
                return False
            
            log_message(f"训练数据准备完成，样本数: {len(X_train)}，特征数: {len(feature_names)}", "INFO")
            
            # 训练模型（传递特征选择策略参数）
            log_message("开始训练模型...", "INFO")
            
            # 【关键步骤2】从配置中获取特征选择策略参数
            feature_selection_strategy = config.FEATURE_SELECTION_STRATEGY
            feature_retention_ratio = config.FEATURE_RETENTION_RATIO
            
            log_message(f"使用特征选择策略: {feature_selection_strategy}, 保留比例: {feature_retention_ratio}", "INFO")
            
            # 【关键步骤3】调用模型模块的train_model函数，传递所有参数
            # 注意：模型模块的train_model函数需要接收这些参数
            self.model = self.model_module.train_model(
                X_train, y_train, 
                X_test, y_test, 
                feature_names, 
                train_sample_info, 
                test_sample_info,
                feature_selection_strategy=feature_selection_strategy,
                feature_retention_ratio=feature_retention_ratio
            )
            
            if self.model is None:
                log_message("模型训练返回None，训练失败", "ERROR")
                return False
            
            # 保存模型
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            model_filename = f"{self.model_type}_model_{timestamp}.pkl"
            model_path = os.path.join(config.MODEL_SAVE_DIR, model_filename)
            
            # 确保保存目录存在
            create_directory_if_not_exists(config.MODEL_SAVE_DIR)
            
            self.model_module.save_model(self.model, model_path)
            log_message(f"模型训练完成并保存到: {model_path}", "INFO")
            
            # 创建最新模型的链接（固定名称的文件）
            latest_model_path = os.path.join(config.MODEL_SAVE_DIR, f"{self.model_type}_model.pkl")
            try:
                if os.path.exists(latest_model_path):
                    os.remove(latest_model_path)
                # 创建硬链接或复制文件
                import shutil
                shutil.copy2(model_path, latest_model_path)
                log_message(f"创建最新模型链接: {latest_model_path}", "INFO")
            except Exception as e:
                log_message(f"创建模型链接失败: {str(e)}", "WARNING")
            
            # 备份旧模型
            backup_old_models()
            
            self.model_loaded = True
            return True
            
        except Exception as e:
            log_message(f"模型训练失败: {str(e)}", "ERROR")
            log_message(f"完整错误信息: {traceback.format_exc()}", "ERROR")
            return False
    
    def predict_today(self):
        """
        预测今天的首板晋级股票（支持多进程）
        
        关键步骤：
        1. 检查是否是交易日
        2. 准备预测数据（启用多进程）
        3. 使用训练好的模型进行预测
        4. 保存和推送预测结果
        
        返回：
            (results_df, high_prob_stocks)
            results_df: 预测结果DataFrame
            high_prob_stocks: 高概率晋级股票列表
        """
        log_message("开始预测今日首板晋级...", "INFO")
        
        # 检查是否是交易日
        if not is_trading_day():
            log_message("今天不是交易日，跳过预测", "INFO")
            return pd.DataFrame(), []
        
        # 确保模型已加载
        if not self.model_loaded:
            if not self.initialize():
                log_message("模型初始化失败，尝试训练新模型...", "WARNING")
                if not self.train_model():
                    log_message("模型训练失败，无法进行预测", "ERROR")
                    return None, []
        
        # 获取当前日期
        today = datetime.now().strftime('%Y-%m-%d')
        
        try:
            # 准备预测数据（启用多进程）
            log_message("准备预测数据（多进程模式）...", "INFO")
            
            # 【关键步骤】传递多进程配置参数到模型模块的prepare_prediction_data函数
            X_pred, prediction_stocks = self.model_module.prepare_prediction_data(
                config.DATA_DIR, today,
                use_multiprocessing=config.ENABLE_MULTIPROCESSING,
                n_processes=config.MULTIPROCESS_WORKERS
            )
            
            if len(X_pred) == 0:
                log_message("今天没有发现首板股票", "INFO")
                return pd.DataFrame(), []
            
            log_message(f"找到 {len(prediction_stocks)} 支首板股票进行预测", "INFO")
            
            # 进行预测
            log_message("进行预测...", "INFO")
            probabilities, predictions = self.model_module.predict(self.model, X_pred)
            
            # 创建结果DataFrame
            results = pd.DataFrame({
                'stock_code': prediction_stocks,
                'probability': probabilities,  # 晋级概率
                'prediction': predictions,    # 预测标签（0/1）
                'date': today,                # 预测日期
                'model_type': self.model_type, # 模型类型
                'predict_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')  # 预测时间
            })
            
            # 按概率排序
            results = results.sort_values('probability', ascending=False).reset_index(drop=True)
            
            # 获取高概率股票（概率≥0.7）
            high_prob_threshold = 0.7
            high_prob_stocks = results[results['probability'] >= high_prob_threshold]['stock_code'].tolist()
            
            # 输出结果
            log_message(f"预测完成，可能晋级股票: {len(high_prob_stocks)} 支", "INFO")
            
            # 保存预测结果
            self.save_prediction_results(results)
            
            return results, high_prob_stocks
            
        except Exception as e:
            log_message(f"预测过程中出现错误: {str(e)}", "ERROR")
            log_message(f"完整错误信息: {traceback.format_exc()}", "ERROR")
            return None, []
    
    def save_prediction_results(self, results_df):
        """
        保存预测结果到文件
        
        保存两种结果：
        1. 详细结果：所有首板股票的预测结果
        2. 摘要结果：只保存概率≥0.6的股票
        
        参数：
            results_df: 预测结果DataFrame
        """
        if results_df is None or len(results_df) == 0:
            return
        
        # 确保目录存在
        details_dir = os.path.join(config.PREDICTION_RESULTS_DIR, "details")
        create_directory_if_not_exists(details_dir)
        create_directory_if_not_exists(config.PREDICTION_RESULTS_DIR)
        
        # 保存详细结果（所有首板股票）
        today_str = datetime.now().strftime('%Y%m%d')
        detail_file = os.path.join(details_dir, f"prediction_detail_{today_str}.csv")
        
        try:
            results_df.to_csv(detail_file, index=False, encoding='utf-8-sig')
            log_message(f"预测详细结果已保存到: {detail_file}", "INFO")
        except Exception as e:
            log_message(f"保存详细结果失败: {str(e)}", "ERROR")
        
        # 保存摘要结果（只保存概率≥0.6的股票）
        summary = results_df[results_df['probability'] >= 0.6].copy()
        if len(summary) > 0:
            summary_file = os.path.join(config.PREDICTION_RESULTS_DIR, f"prediction_summary_{today_str}.csv")
            try:
                summary.to_csv(summary_file, index=False, encoding='utf-8-sig')
                log_message(f"预测摘要结果已保存到: {summary_file}", "INFO")
            except Exception as e:
                log_message(f"保存摘要结果失败: {str(e)}", "ERROR")
            
            # 输出到控制台
            print("\n" + "="*60)
            print("首板晋级预测结果 - LightGBM模型")
            print("="*60)
            print(f"预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"首板股票数量: {len(results_df)}")
            print(f"高概率晋级股票 (概率≥0.7): {len(results_df[results_df['probability'] >= 0.7])}")
            print("-"*60)
            
            if len(summary) > 0:
                print("\n推荐关注股票 (概率≥0.6):")
                for _, row in summary.iterrows():
                    print(f"  {row['stock_code']}: {row['probability']:.2%}")
            else:
                print("\n暂无推荐股票 (所有股票晋级概率 < 0.6)")
            
            print("="*60)
            
            # 推送概率≥0.6的首板晋级股票
            self.push_prediction_results(today_str, summary)
        else:
            log_message("没有概率≥0.6的股票，不保存摘要结果", "INFO")
            # 推送无满足条件股票的消息
            self.push_prediction_results(today_str, summary)
    
    def push_prediction_results(self, date_str, summary_df):
        """
        推送首板晋级预测结果（概率≥0.6的股票）
        使用WxPusher进行微信推送
        
        参数：
            date_str: 日期字符串
            summary_df: 摘要结果DataFrame
        """
        if not config.WXPUSHER_ENABLED:
            return
            
        # 构造推送消息
        if len(summary_df) > 0:
            stock_list = [f"{row['stock_code']} ({row['probability']:.2%})" for _, row in summary_df.iterrows()]
            message = f"LightGBM【首板晋级预测】{date_str}\n推荐关注股票（概率≥0.6）：\n{', '.join(stock_list)}\n模型类型：{summary_df.iloc[0]['model_type']}"
        else:
            message = f"LightGBM【首板晋级预测】{date_str}\n无满足条件（概率≥0.6）的首板晋级股票"
        
        try:
            # 调用微信推送接口
            WxPusher.send_message(
                message,
                uids=['<uids>'],  # 请替换为实际接收者UID
                topic_ids=['39277'],  # 请替换为实际推送主题ID
                token='AT_hKGG0UfwrCP7bpcsO8cbQkrc4bZ9G3RX'  # 请替换为实际WxPusher Token
            )
            log_message("首板晋级预测结果推送成功", "INFO")
        except Exception as e:
            log_message(f"首板晋级预测结果推送失败: {str(e)}", "ERROR")

# ============================================================================
# 定时任务函数
# ============================================================================
def scheduled_training_task():
    """
    定时训练任务（每月第一个周六执行）
    
    执行步骤：
    1. 检查是否是训练日
    2. 创建ModelManager
    3. 训练模型
    """
    log_message("定时训练任务开始...", "INFO")
    
    # 检查是否是训练日
    if not is_training_day():
        log_message("今天不是训练日（每月第一个周六），跳过训练", "INFO")
        return
    
    # 训练模型
    model_manager = ModelManager()
    success = model_manager.train_model(force_retrain=True)
    
    if success:
        log_message("定时训练任务完成", "INFO")
    else:
        log_message("定时训练任务失败", "ERROR")

def scheduled_prediction_task():
    """
    定时预测任务（每日20:55执行）
    
    执行步骤：
    1. 检查是否是交易日
    2. 创建ModelManager
    3. 执行预测
    """
    log_message("定时预测任务开始...", "INFO")
    
    # 检查是否是交易日
    if not is_trading_day():
        log_message("今天不是交易日，跳过预测", "INFO")
        return
    
    # 执行预测
    model_manager = ModelManager()
    model_manager.initialize()
    results, high_prob_stocks = model_manager.predict_today()
    
    if results is not None:
        log_message("定时预测任务完成", "INFO")
    else:
        log_message("定时预测任务失败", "ERROR")

# ============================================================================
# 命令行接口
# ============================================================================
def manual_train(model_type=None):
    """
    手动训练模型
    
    参数：
        model_type: 模型类型，None表示使用当前配置的模型类型
    
    返回：
        True如果训练成功，否则False
    """
    log_message("手动训练模式启动...", "INFO")
    
    model_manager = ModelManager(model_type)
    success = model_manager.train_model(force_retrain=True)
    
    if success:
        log_message("手动训练完成", "INFO")
    else:
        log_message("手动训练失败", "ERROR")
    
    return success

def manual_predict(model_type=None):
    """
    手动执行预测
    
    参数：
        model_type: 模型类型，None表示使用当前配置的模型类型
    
    返回：
        True如果预测成功，否则False
    """
    log_message("手动预测模式启动...", "INFO")
    
    model_manager = ModelManager(model_type)
    if not model_manager.initialize():
        log_message("模型初始化失败，尝试训练新模型...", "WARNING")
        if not model_manager.train_model():
            log_message("模型训练失败，无法进行预测", "ERROR")
            return False
    
    results, high_prob_stocks = model_manager.predict_today()
    
    if results is not None:
        log_message("手动预测完成", "INFO")
        return True
    else:
        log_message("手动预测失败", "ERROR")
        return False

def manual_retrain_if_needed(model_type=None):
    """
    如果需要则重新训练模型（检查模型年龄）
    
    参数：
        model_type: 模型类型，None表示使用当前配置的模型类型
    
    返回：
        True如果训练成功或不需要训练，否则False
    """
    log_message("检查模型是否需要重新训练...", "INFO")
    
    model_manager = ModelManager(model_type)
    model_path = get_latest_model_path(model_type)
    if model_path and os.path.exists(model_path):
        # 检查模型年龄
        try:
            model_age = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(model_path))).days
            
            if model_age >= 30:
                log_message(f"模型已过期 ({model_age}天)，开始重新训练...", "INFO")
                return manual_train(model_type)
            else:
                log_message(f"模型较新 ({model_age}天)，无需重新训练", "INFO")
                return True
        except Exception as e:
            log_message(f"检查模型年龄失败: {str(e)}，尝试重新训练", "WARNING")
            return manual_train(model_type)
    else:
        log_message("未找到模型文件，开始训练新模型...", "INFO")
        return manual_train(model_type)

# ============================================================================
# 主程序
# ============================================================================
def setup_schedule():
    """
    设置定时任务
    
    设置两种定时任务：
    1. 每日预测任务（20:55执行）
    2. 每月训练任务（每月第一个周六的指定时间）
    
    定时任务会每分钟检查一次是否需要执行
    """
    log_message("设置定时任务...", "INFO")
    
    # 每日预测任务（20:55执行）
    schedule.every().day.at(config.PREDICTION_TIME).do(scheduled_prediction_task)
    log_message(f"每日预测任务已设置: {config.PREDICTION_TIME}", "INFO")
    
    # 每月训练任务（每月第一个周六的指定时间）
    schedule.every().saturday.at(config.TRAINING_TIME).do(scheduled_training_task)
    log_message(f"每月训练任务已设置: 每周六 {config.TRAINING_TIME}（仅每月第一个周六执行）", "INFO")
    
    # 每分钟检查一次是否需要执行任务
    log_message("定时任务已启动，等待执行...", "INFO")
    while True:
        schedule.run_pending()
        time.sleep(60)

def main():
    """
    主函数
    
    执行步骤：
    1. 显示系统信息
    2. 创建必要目录
    3. 检查可用模型
    4. 处理命令行参数或进入交互模式
    5. 根据运行模式执行相应操作
    """
    print("="*60)
    print("首板晋级预测模型系统 - LightGBM梯度提升框架版本（多进程优化版）")
    print("="*60)
    print(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"数据目录: {config.DATA_DIR}")
    print(f"运行模式: {config.RUN_MODE}")
    print(f"使用模型: {config.CURRENT_MODEL_TYPE} (LightGBM)")
    
    # 显示多进程配置
    print(f"多进程模式: {'启用' if config.ENABLE_MULTIPROCESSING else '禁用'}")
    if config.ENABLE_MULTIPROCESSING:
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        print(f"CPU核心数: {cpu_count}")
        print(f"多进程工作进程数: {config.MULTIPROCESS_WORKERS if config.MULTIPROCESS_WORKERS else '自动（CPU核心数-3）'}")
    
    # 显示特征选择配置
    print(f"特征选择策略: {config.FEATURE_SELECTION_STRATEGY}")
    if config.FEATURE_SELECTION_STRATEGY == "top_k":
        print(f"特征保留比例: {config.FEATURE_RETENTION_RATIO:.1%}")
    
    print(f"预测时间: 交易日 {config.PREDICTION_TIME}")
    print(f"训练时间: 每月第一个周六 {config.TRAINING_TIME}")
    print("="*60)
    
    # 创建必要的目录
    setup_directories()
    
    # 检查可用的模型
    available_models = get_available_models()
    if not available_models:
        log_message("错误: 没有可用的模型模块", "ERROR")
        return
    
    # 处理命令行参数
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
        
        # 检查是否有模型类型参数
        model_type = config.CURRENT_MODEL_TYPE
        if len(sys.argv) > 2 and sys.argv[2].lower() in available_models:
            model_type = sys.argv[2].lower()
            log_message(f"使用指定的模型: {model_type}", "INFO")
        elif len(sys.argv) > 2 and not sys.argv[2].lower() in available_models:
            log_message(f"警告: 模型 '{sys.argv[2].lower()}' 不可用，可用模型: {available_models}", "WARNING")
            if available_models:
                model_type = available_models[0]
                log_message(f"已切换到模型: {model_type}", "INFO")
        
        # 检查特征选择策略参数（可选）
        # 可以扩展支持命令行参数覆盖配置
        feature_strategy = None
        feature_ratio = None
        
        # 简单解析可选参数
        for i, arg in enumerate(sys.argv):
            if arg == "--feature-strategy" and i+1 < len(sys.argv):
                feature_strategy = sys.argv[i+1]
                if feature_strategy in ["mean", "median", "top_k", "percentile"]:
                    config.FEATURE_SELECTION_STRATEGY = feature_strategy
                    log_message(f"使用命令行指定的特征选择策略: {feature_strategy}", "INFO")
            elif arg == "--feature-ratio" and i+1 < len(sys.argv):
                try:
                    feature_ratio = float(sys.argv[i+1])
                    if 0 < feature_ratio <= 1:
                        config.FEATURE_RETENTION_RATIO = feature_ratio
                        log_message(f"使用命令行指定的特征保留比例: {feature_ratio}", "INFO")
                except ValueError:
                    log_message(f"无效的特征保留比例: {sys.argv[i+1]}，使用默认值", "WARNING")
        
        if command == "train":
            success = manual_train(model_type)
            # 训练完成后直接退出，不进入定时任务
            return success
        elif command == "predict":
            success = manual_predict(model_type)
            # 预测完成后直接退出
            return success
        elif command == "retrain":
            success = manual_retrain_if_needed(model_type)
            # 重新训练完成后直接退出
            return success
        elif command == "schedule":
            config.RUN_MODE = "schedule"
            log_message("切换到定时任务模式...", "INFO")
        elif command == "help" or command == "-h" or command == "--help":
            print("\n使用说明:")
            print("  python main.py train [model_type]     # 训练指定模型")
            print("  python main.py predict [model_type]   # 使用指定模型执行预测")
            print("  python main.py retrain [model_type]   # 检查并重新训练指定模型")
            print("  python main.py schedule               # 启动定时任务模式")
            print("  python main.py                        # 启动交互模式")
            print("  python main.py train lightgbm --feature-strategy top_k --feature-ratio 0.7")
            print(f"\n可用模型类型: {', '.join(available_models)}")
            print("\n特征选择策略:")
            print("  --feature-strategy: mean|median|top_k|percentile")
            print("  --feature-ratio: 0-1之间的浮点数（仅top_k策略有效）")
            return
        else:
            print(f"未知命令: {command}")
            print("可用命令: train, predict, retrain, schedule, help")
            return
    
    # 根据运行模式执行
    if config.RUN_MODE == "schedule":
        log_message("启动定时任务模式...", "INFO")
        
        # 首次启动时检查模型是否需要训练
        if is_trading_day():
            manual_retrain_if_needed()
        
        # 启动定时任务
        setup_schedule()
    else:
        log_message("启动交互模式...", "INFO")
        
        # 显示可用模型
        print(f"\n当前可用模型: {', '.join(available_models)}")
        print(f"当前使用模型: {config.CURRENT_MODEL_TYPE}")
        
        # 交互式菜单
        while True:
            print("\n请选择操作:")
            print("1. 训练模型")
            print("2. 执行预测")
            print("3. 检查并重新训练模型")
            print("4. 查看/修改特征选择配置")
            print("5. 切换到定时任务模式")
            print("6. 退出程序")
            
            try:
                choice = input("\n请输入选项 (1-6): ").strip()
                
                if choice == "1":
                    # 让用户选择模型类型
                    print(f"\n可用模型: {', '.join(available_models)}")
                    model_choice = input(f"请输入模型类型 (默认: {config.CURRENT_MODEL_TYPE}): ").strip()
                    
                    # 询问是否修改特征选择配置
                    modify_config = input("是否修改特征选择配置? (y/N): ").strip().lower()
                    if modify_config == 'y':
                        print("\n特征选择策略:")
                        print("  1. mean - 选择重要性超过平均值的特征")
                        print("  2. median - 选择重要性超过中位数的特征")
                        print("  3. top_k - 选择最重要的k个特征（默认）")
                        print("  4. percentile - 选择重要性在某个百分位以上的特征")
                        
                        strategy_choice = input(f"请输入特征选择策略 (默认: {config.FEATURE_SELECTION_STRATEGY}): ").strip()
                        if strategy_choice in ["mean", "median", "top_k", "percentile"]:
                            config.FEATURE_SELECTION_STRATEGY = strategy_choice
                        
                        # 如果选择top_k，询问保留比例
                        if config.FEATURE_SELECTION_STRATEGY == "top_k":
                            ratio_input = input(f"请输入特征保留比例 (0-1, 默认: {config.FEATURE_RETENTION_RATIO}): ").strip()
                            if ratio_input:
                                try:
                                    ratio = float(ratio_input)
                                    if 0 < ratio <= 1:
                                        config.FEATURE_RETENTION_RATIO = ratio
                                except ValueError:
                                    print("无效的输入，使用默认值")
                    
                    if model_choice in available_models:
                        manual_train(model_choice)
                    else:
                        manual_train()
                elif choice == "2":
                    # 让用户选择模型类型
                    print(f"\n可用模型: {', '.join(available_models)}")
                    model_choice = input(f"请输入模型类型 (默认: {config.CURRENT_MODEL_TYPE}): ").strip()
                    if model_choice in available_models:
                        manual_predict(model_choice)
                    else:
                        manual_predict()
                elif choice == "3":
                    # 让用户选择模型类型
                    print(f"\n可用模型: {', '.join(available_models)}")
                    model_choice = input(f"请输入模型类型 (默认: {config.CURRENT_MODEL_TYPE}): ").strip()
                    if model_choice in available_models:
                        manual_retrain_if_needed(model_choice)
                    else:
                        manual_retrain_if_needed()
                elif choice == "4":
                    print("\n当前特征选择配置:")
                    print(f"  策略: {config.FEATURE_SELECTION_STRATEGY}")
                    print(f"  保留比例: {config.FEATURE_RETENTION_RATIO}")
                    
                    modify = input("是否修改配置? (y/N): ").strip().lower()
                    if modify == 'y':
                        print("\n特征选择策略:")
                        print("  1. mean - 选择重要性超过平均值的特征")
                        print("  2. median - 选择重要性超过中位数的特征")
                        print("  3. top_k - 选择最重要的k个特征")
                        print("  4. percentile - 选择重要性在某个百分位以上的特征")
                        
                        new_strategy = input(f"请输入新的特征选择策略 (当前: {config.FEATURE_SELECTION_STRATEGY}): ").strip()
                        if new_strategy in ["mean", "median", "top_k", "percentile"]:
                            config.FEATURE_SELECTION_STRATEGY = new_strategy
                        
                        if config.FEATURE_SELECTION_STRATEGY == "top_k":
                            new_ratio = input(f"请输入新的特征保留比例 (当前: {config.FEATURE_RETENTION_RATIO}): ").strip()
                            if new_ratio:
                                try:
                                    ratio = float(new_ratio)
                                    if 0 < ratio <= 1:
                                        config.FEATURE_RETENTION_RATIO = ratio
                                except ValueError:
                                    print("无效的输入，保持原值")
                        
                        print("配置已更新!")
                elif choice == "5":
                    config.RUN_MODE = "schedule"
                    log_message("切换到定时任务模式...", "INFO")
                    break
                elif choice == "6":
                    log_message("程序退出", "INFO")
                    return
                else:
                    print("无效选项，请重新输入")
            except KeyboardInterrupt:
                log_message("用户中断操作", "INFO")
                break
            except Exception as e:
                log_message(f"输入错误: {str(e)}", "ERROR")
        
        # 如果选择了定时任务模式，启动定时任务
        if config.RUN_MODE == "schedule":
            # 首次启动时检查模型是否需要训练
            if is_trading_day():
                manual_retrain_if_needed()
            
            setup_schedule()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_message("程序被用户中断", "INFO")
    except Exception as e:
        log_message(f"程序运行出错: {str(e)}", "ERROR")
        import traceback
        traceback.print_exc()