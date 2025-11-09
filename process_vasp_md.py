from ase.io.vasp import read_vasp_xml
from ase.io import read
import os
import numpy as np
import argparse
import math

# 价态配置
CHARGE_STATES = {
    'm1': -1,    # 负价态
    '0': 0,      # 中性
    'p1': 1      # 正价态
}

# MD数据路径
MD_SUBFOLDER = 'MD/300'


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='处理VASP MD计算结果并添加价态信息')
    parser.add_argument('--test_rate', type=float, default=0.2,
                        help='测试集比例 (默认: 0.2)')
    parser.add_argument('--output_train', type=str, default='train_chg_md',
                        help='训练集输出文件名（不含扩展名，默认: train_chg_md）')
    parser.add_argument('--output_test', type=str, default='test_chg_md',
                        help='测试集输出文件名（不含扩展名，默认: test_chg_md）')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子 (默认: 42)')
    parser.add_argument('--sample_rate', type=float, default=0.25,
                        help='每个价态随机抽样比例 (默认: 0.25)')
    return parser.parse_args()


def write_extended_xyz_with_charge(file, atoms, charge_state, class_idx=2, scale=0.9139659136411754, fps_idx=-1):
    """自定义函数，以扩展XYZ格式写入结构，包含价态信息"""
    cell = atoms.get_cell()
    positions = atoms.get_positions()
    forces = atoms.get_forces()
    energy = atoms.get_potential_energy()
    free_energy = energy  # 在VASP中，如果没有entropy贡献，这两个值相同

    species = atoms.get_chemical_symbols()

    # 尝试获取stress（Voigt格式：xx, yy, zz, yz, xz, xy）
    try:
        stress = atoms.get_stress()  # 默认返回Voigt格式
    except Exception:
        # 如果无法获取stress，使用零应力（Voigt格式：6个分量）
        stress = np.zeros(6)

    # 构建lattice字符串
    lattice_str = f'"{cell[0, 0]} {cell[0, 1]} {cell[0, 2]} {cell[1, 0]} {cell[1, 1]} {cell[1, 2]} {cell[2, 0]} {cell[2, 1]} {cell[2, 2]}"'

    # 构建stress字符串（与combine_vasprun_charge.py保持一致的格式）
    # Voigt格式: [xx, yy, zz, yz, xz, xy] -> 索引 [0, 1, 2, 3, 4, 5]
    stress_str = f'"{stress[0]} {stress[3]} {stress[4]} {stress[3]} {stress[1]} {stress[5]} {stress[4]} {stress[5]} {stress[2]}"'

    # 写入头部信息，添加charge_states字段
    header = f'{len(atoms)}\n'
    header += f'Lattice={lattice_str} Properties=species:S:1:pos:R:3:forces:R:3:charge_states:R:1 '
    header += f'class={class_idx} scale={scale} fps_idx={fps_idx} '
    header += f'energy={energy} stress={stress_str} '
    header += f'free_energy={free_energy} tot_charge={charge_state} pbc="T T T"'

    file.write(header + '\n')

    # 写入原子信息，每行末尾添加价态信息
    for i in range(len(atoms)):
        line = f'{species[i]} {positions[i, 0]} {positions[i, 1]} {positions[i, 2]} '
        line += f'{forces[i, 0]} {forces[i, 1]} {forces[i, 2]} {charge_state}\n'
        file.write(line)


def collect_md_structures_by_charge_state(_args):
    """收集不同价态的MD结构数据，结构从XDATCAR读取，其他信息从vasprun.xml读取"""
    structures_by_charge = {charge: [] for charge in CHARGE_STATES.keys()}

    print("开始收集MD结构数据...")
    for charge_name, charge_value in CHARGE_STATES.items():
        # 构建文件路径
        vasprun_path = os.path.join(charge_name, MD_SUBFOLDER, 'vasprun.xml')
        xdatcar_path = os.path.join(charge_name, MD_SUBFOLDER, 'XDATCAR')

        # 检查文件是否存在
        if not os.path.exists(vasprun_path):
            print(f"警告: {vasprun_path} 未找到!")
            continue
        if not os.path.exists(xdatcar_path):
            print(f"警告: {xdatcar_path} 未找到!")
            continue

        print(f"读取 {xdatcar_path} 和 {vasprun_path}...")
        try:
            # 从XDATCAR读取所有结构（包含晶格和原子位置）
            xdatcar_structures = read(xdatcar_path, index=':')
            print(f"  从 {xdatcar_path} 读取了 {len(xdatcar_structures)} 个结构")

            # 从vasprun.xml读取所有MD步骤的结构（包含能量、力、应力等）
            vasprun_structures = []
            idx = 0
            while True:
                try:
                    atoms = read_vasp_xml(vasprun_path, index=idx)
                    vasprun_structures.append(atoms)
                    idx += 1
                except (IndexError, StopIteration):
                    break

            print(f"  从 {vasprun_path} 读取了 {len(vasprun_structures)} 个MD结构")

            # 检查两个文件中的结构数量是否一致
            if len(xdatcar_structures) != len(vasprun_structures):
                print(f"  警告: XDATCAR ({len(xdatcar_structures)}) 和 vasprun.xml ({len(vasprun_structures)}) 的结构数量不一致!")
                # 使用较小的数量
                n_structures = min(len(xdatcar_structures), len(vasprun_structures))
                print(f"  将只使用前 {n_structures} 个结构")
            else:
                n_structures = len(xdatcar_structures)

            # 合并结构信息：从XDATCAR获取结构，从vasprun.xml获取其他信息
            for i in range(n_structures):
                # 从XDATCAR获取晶格和位置
                combined_atoms = xdatcar_structures[i].copy()

                # 从vasprun.xml获取能量、力、应力等信息
                vasprun_atoms = vasprun_structures[i]

                # 设置能量
                combined_atoms.calc = vasprun_atoms.calc

                # 将合并后的结构添加到列表
                structures_by_charge[charge_name].append((combined_atoms, charge_value))

        except Exception as e:
            import traceback
            print(f"读取文件时出错: {str(e)}")
            print("详细错误信息:")
            traceback.print_exc()

    return structures_by_charge


def sample_structures_by_charge(structures_by_charge, sample_rate, seed):
    """对每个价态进行随机抽样"""
    if sample_rate >= 1.0:
        return {charge: list(structures) for charge, structures in structures_by_charge.items()}

    rng = np.random.default_rng(seed)
    sampled_structures = {}

    for charge_name, structures in structures_by_charge.items():
        n_structures = len(structures)
        if n_structures == 0:
            sampled_structures[charge_name] = []
            continue

        n_sample = max(1, int(math.ceil(n_structures * sample_rate)))
        if n_sample >= n_structures:
            sampled_structures[charge_name] = list(structures)
            print(f"价态 {charge_name}: 数据量较少，保留全部 {n_structures} 个结构")
            continue

        sampled_indices = rng.choice(n_structures, size=n_sample, replace=False)
        sampled_indices.sort()
        sampled_structures[charge_name] = [structures[i] for i in sampled_indices]
        print(f"价态 {charge_name}: 共 {n_structures} 个结构，抽样 {n_sample} 个")

    return sampled_structures


def split_train_test(structures_by_charge, test_rate, seed=42):
    """按价态划分训练集和测试集"""
    np.random.seed(seed)

    train_structures = {}
    test_structures = {}

    for charge_name, structures in structures_by_charge.items():
        n_structures = len(structures)
        n_test = int(n_structures * test_rate)

        if n_test > 0:
            test_indices = np.random.choice(n_structures, n_test, replace=False)
            test_structures[charge_name] = [structures[i] for i in test_indices]
            train_structures[charge_name] = [structures[i] for i in range(n_structures) if i not in test_indices]
        else:
            train_structures[charge_name] = structures
            test_structures[charge_name] = []

        print(f"价态 {charge_name}: 训练集 {len(train_structures[charge_name])} 个, 测试集 {len(test_structures[charge_name])} 个")

    return train_structures, test_structures


def write_structures_to_file(structures_by_charge, filename):
    """将结构写入文件"""
    structure_count = 0

    with open(filename, 'w') as f:
        for charge_name, structures in structures_by_charge.items():
            for idx, (atoms, charge_value) in enumerate(structures):
                try:
                    write_extended_xyz_with_charge(f, atoms, charge_value)
                    structure_count += 1
                except Exception as e:
                    import traceback
                    print(f"写入价态 {charge_name} 第 {idx} 个结构时出错: {str(e)}")
                    print("详细错误信息:")
                    traceback.print_exc()
                    continue

    return structure_count


def main():
    # 解析命令行参数
    args = parse_arguments()

    print("配置参数:")
    print(f"  测试集比例: {args.test_rate}")
    print(f"  每个价态抽样比例: {args.sample_rate}")
    print(f"  训练集输出: {args.output_train}.xyz")
    print(f"  测试集输出: {args.output_test}.xyz")
    print(f"  随机种子: {args.seed}")
    print(f"  支持的价态: {list(CHARGE_STATES.keys())}")
    print(f"  结构数据路径: <charge_state>/{MD_SUBFOLDER}/XDATCAR")
    print(f"  能量/力/应力路径: <charge_state>/{MD_SUBFOLDER}/vasprun.xml")
    print()

    # 收集所有MD结构数据
    structures_by_charge = collect_md_structures_by_charge_state(args)

    # 抽样
    sampled_structures_by_charge = sample_structures_by_charge(
        structures_by_charge, args.sample_rate, args.seed
    )

    # 检查是否有数据
    total_structures = sum(len(structures) for structures in sampled_structures_by_charge.values())
    if total_structures == 0:
        print("错误: 没有找到任何MD结构数据!")
        return

    print(f"\n抽样后总共保留 {total_structures} 个MD结构")
    for charge_name, structures in sampled_structures_by_charge.items():
        print(f"  价态 {charge_name}: {len(structures)} 个结构")
    print()

    # 划分训练集和测试集
    train_structures, test_structures = split_train_test(sampled_structures_by_charge, args.test_rate, args.seed)

    # 写入训练集文件
    train_filename = f"{args.output_train}.xyz"
    train_count = write_structures_to_file(train_structures, train_filename)

    # 写入测试集文件
    test_filename = f"{args.output_test}.xyz"
    test_count = write_structures_to_file(test_structures, test_filename)

    print()
    print("成功保存:")
    print(f"  训练集: {train_count} 个结构 -> {train_filename}")
    print(f"  测试集: {test_count} 个结构 -> {test_filename}")
    print("完成!")


if __name__ == "__main__":
    main()
