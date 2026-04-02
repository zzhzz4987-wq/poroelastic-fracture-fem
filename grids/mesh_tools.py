import gmsh
import os

def enforce_y_symmetry(symmetry_y_coord):
    """
    抓取当前 Gmsh 模型，并沿着指定的 Y 轴坐标进行绝对精确的镜像复制与拓扑缝合。
    相比原作者的版本，修复了多类型单元遍历可能遗漏最大 ID 的 Bug。
    """
    entity_data_map = {}
    max_entity_id = 0
    max_node_id = 0
    max_elem_id = 0

    # 1. 全面扫描并缓存当前半区模型的所有数据
    all_entities = gmsh.model.getEntities()
    
    for dim, tag in all_entities:
        max_entity_id = max(max_entity_id, tag)
        
        boundaries = gmsh.model.getBoundary([(dim, tag)])
        nodes_data = gmsh.model.mesh.getNodes(dim, tag)
        elems_data = gmsh.model.mesh.getElements(dim, tag)
        
        entity_data_map[(dim, tag)] = (boundaries, nodes_data, elems_data)

        # 更新全局最大的节点 ID
        if len(nodes_data[0]) > 0:
            max_node_id = max(max_node_id, max(nodes_data[0]))
            
        # 🚀 修复 Bug：遍历所有可能存在的单元类型，而不仅仅是 [0]
        if len(elems_data[1]) > 0:
            for elem_tag_list in elems_data[1]:
                max_elem_id = max(max_elem_id, max(elem_tag_list))

    # 2. 以最大 ID 为安全偏移量，执行绝对安全的物理镜像
    # 必须排序，保证按照 点(0)->线(1)->面(2) 的拓扑顺序生成
    for (dim, tag) in sorted(entity_data_map.keys()):
        bnd, nodes, elems = entity_data_map[(dim, tag)]
        
        new_tag = tag + max_entity_id
        new_bnd = [b[1] + max_entity_id for b in bnd]
        
        gmsh.model.addDiscreteEntity(dim, new_tag, new_bnd)

        # 坐标重映射：基于对称轴计算新的 Y 坐标
        new_coords = []
        old_coords = nodes[1]
        for i in range(0, len(old_coords), 3):
            x, y, z = old_coords[i], old_coords[i+1], old_coords[i+2]
            new_y = symmetry_y_coord * 2.0 - y
            new_coords.extend([x, new_y, z])

        gmsh.model.mesh.addNodes(dim, new_tag, nodes[0] + max_node_id, new_coords)

        gmsh.model.mesh.addElements(dim, new_tag, elems[0],
                                    [t + max_elem_id for t in elems[1]],
                                    [n + max_node_id for n in elems[2]])

    # 3. 缝合对称轴上重合的节点
    gmsh.model.mesh.removeDuplicateNodes()


def strip_1d_elements(filepath):
    """
    清洗网格文件，剥离所有 1D 线单元，确保 DUNE 能够安全读取 2D 纯元网格。
    使用更安全的 with open 上下文管理器，替代原版可能导致文件句柄泄漏的写法。
    """
    with open(filepath, "r") as f:
        lines = f.readlines()

    out_lines = []
    in_elements_block = False
    header_idx = -1
    removed_count = 0
    original_count = 0

    for line in lines:
        stripped_line = line.strip()
        
        if stripped_line == '$Elements':
            in_elements_block = True
            out_lines.append(line)
            continue
        if stripped_line == '$EndElements':
            in_elements_block = False
            out_lines.append(line)
            continue

        if in_elements_block:
            if header_idx == -1:
                # 记录总数所在的行索引，先用占位符顶替
                header_idx = len(out_lines)
                original_count = int(stripped_line)
                out_lines.append("###TOTAL_ELEMENTS###\n")
                continue

            data = stripped_line.split()
            # Gmsh MSH 2.2 格式中，类型 1 代表 2-node line
            if len(data) > 1 and int(data[1]) == 1:
                removed_count += 1
                continue

        out_lines.append(line)

    # 计算真实单元数量并替换回文件中
    final_count = original_count - removed_count
    out_lines[header_idx] = f"{final_count}\n"

    with open(filepath, "w") as f:
        f.writelines(out_lines)