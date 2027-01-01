#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
الملف التشغيلي لمشروع Q5 — يصغّر النماذج الجاهزة ويشغّلها وهي مضغوطة

التشغيل:
    python الملف_التشغيلي.py                                          ← قائمة بالعربي (الأسهل)
    python الملف_التشغيلي.py compress Qwen/Qwen2.5-0.5B-Instruct      ← اضغط نموذج محادثة
    python الملف_التشغيلي.py compress segmind/tiny-sd                 ← اضغط نموذج يرسم صور
    python الملف_التشغيلي.py chat                                     ← اتكلم مع آخر نموذج ضغطته (أو خلّيه يرسم)
    python الملف_التشغيلي.py afnn AFNN0.py best.pt --images صوري      ← اضغط نموذج AFNN بتاعك
    python الملف_التشغيلي.py fan مجلد_FAN model.pt --images صوري      ← اضغط نموذج FAN بتاعك
    python الملف_التشغيلي.py own --code net.py --weights net.pth --images صوري   ← اضغط شبكة كتبتها انت
    python الملف_التشغيلي.py unpack models/اسم_النموذج                ← رجّع المضغوط ملف عادي
    python الملف_التشغيلي.py demo                                     ← تجربة سريعة: 7 أنواع شبكات قبل وبعد
    python الملف_التشغيلي.py test                                     ← هل كل شيء سليم؟

المكتبات الناقصة تُفحص وتُنزَّل تلقائياً عند التشغيل.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from q5 import bootstrap  # noqa: E402  (standard library only)


def main() -> int:
    bootstrap.setup_console()
    bootstrap.ensure_dependencies(allow_install="--no-install" not in sys.argv,
                                  install_cuda="--install-cuda" in sys.argv)
    from q5.cli import main as cli_main
    return cli_main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
