"""Pytest 全局前置：在导入应用模块前默认设置 APP_ENV=test，避免触发生产环境密钥强校验。"""
import os

os.environ.setdefault("APP_ENV", "test")
