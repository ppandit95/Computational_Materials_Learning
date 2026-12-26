from python.elastic_memory import estimate_elasticity_memory

grids = [
    (2160, 2160),
    (8000, 8000),
    (128, 128, 128),
    (512, 512, 512),
    (1024, 1024, 1024),
]

for shape in grids:
    memory = estimate_elasticity_memory(shape)
    print(f"\nGrid: {shape}")

    for name, size in memory.items():
        gib = size / 1024**3
        print(f"{name:20s}: {gib:10.3f} GiB")
