"""离线小考场的公共错误类型。"""


class QuizError(ValueError):
    """只包含可公开的错误说明，不带逐题内容。"""
