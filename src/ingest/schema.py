# 표준 스키마
STANDARD_COLUMNS = [
    "time",
    "i_a",
    "i_b",
    "i_c",
    "u_a",
    "u_b",
    "u_c",
    "speed",
    "torque",
    "label",
]

# 예시 매핑(원본 열명이 다를 때 이곳에 추가)
EXAMPLE_MAPPING = {
    "timestamp": "time",
    "Timestamp": "time",
    "ia": "i_a",
    "IA": "i_a",
    "Ia": "i_a",
    "ib": "i_b",
    "IB": "i_b",
    "Ib": "i_b",
    "ic": "i_c",
    "IC": "i_c",
    "Ic": "i_c",
    "ua": "u_a",
    "ub": "u_b",
    "uc": "u_c",
    "n": "speed",
    "tq": "torque",
    "y": "label",
    "Y": "label",
    "FDD": "label",
    "fault": "label",
    "Fault": "label",
}
