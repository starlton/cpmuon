"""Plan the proxy sweep for a target model, using the law fitted in the report.

    python examples/plan_a_proxy.py
"""
import cpmuon

law = cpmuon.TransferLaw.paper("mup")
print(law.summary(), "\n")

# The law's absolute level was fitted on FineWeb-edu text with batch 32 x 128 tokens. On your own data, run ONE proxy
# sweep, then anchor the law to it: the shape (how the optimum moves with width and length) is what carries over.
measured_at_1k = -5.9                      # say your proxy sweep at 128w, 1,000 steps found 2^-5.9
mine = law.anchored(width=128, steps=1000, log2_lr=measured_at_1k)

plan = cpmuon.suggest_proxy(target_width=1536, target_depth=24, target_steps=8000, law=mine)
print(plan, "\n")
lo, hi = mine.interval(128, 8000)
print(f"90% band for the proxy optimum at 8,000 steps: 2^{lo:.2f} .. 2^{hi:.2f}")
print(f"predicted width drift at 8,000 steps: {mine.drift_at(8000):+.2f} octaves per width doubling (|drift| < 0.25 transfers)")
