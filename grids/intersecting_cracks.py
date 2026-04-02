import gmsh
from grids.mesh_tools import enforce_y_symmetry, strip_1d_elements

def build_fracture_mesh(size_bulk, size_crack, width=4.0, height=4.0, output_name="intersecting_cracks"):
    """
    生成一个包含两条初始裂缝的局部加密网格 (相交/汇合裂缝算例)。
    一条水平主裂缝，一条天然垂直裂缝。
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2) # DUNE 强制兼容要求

    gmsh.model.add(output_name)
    geo = gmsh.model.geo

    # 1. 绘制下半区 (y 从 0 到 height/2)
    y_sym = height / 2.0
    l = width
    
    # 依据作者尺寸定义点位
    p1 = geo.addPoint(0, 0, 0, size_bulk)
    p2 = geo.addPoint(l, 0, 0, size_bulk)
    p3 = geo.addPoint(l, y_sym, 0, size_crack)
    p4 = geo.addPoint(l/2 + 3*l/20, y_sym, 0, size_crack) # (2.6, 2.0)
    p5 = geo.addPoint(l/2 - l/20, y_sym, 0, size_crack)   # (1.8, 2.0)
    p6 = geo.addPoint(0, y_sym, 0, size_crack)
    
    # 垂直裂缝下半段的下端点
    p8 = geo.addPoint(l/2 + 3*l/20, y_sym - l/20, 0, size_crack) # (2.6, 1.8)

    # 绘制半区边界线
    l1 = geo.addLine(p1, p2)
    l2 = geo.addLine(p2, p3)
    l3 = geo.addLine(p3, p4)
    l4 = geo.addLine(p4, p5)
    l5 = geo.addLine(p5, p6)
    l6 = geo.addLine(p6, p1)
    
    # 嵌入在面内部的 1D 垂直线段
    lf = geo.addLine(p4, p8)

    # 形成面
    geo.addCurveLoop([l1, l2, l3, l4, l5, l6], 1)
    rect = geo.addPlaneSurface([1], 1)
    geo.synchronize()
    
    # 强制让网格贴合内部嵌入线段
    gmsh.model.mesh.embed(1, [lf], 2, rect)

    # 2. 物理驱动的动态网格加密
    def density_field(dim, tag, x, y, z, lc):
        # 沿 y=2.0 (水平) 和 x=2.6 (垂直) 进行十字交叉的高密度加密
        distance_y = abs(y - y_sym)
        distance_x = abs(x - (l/2 + 3*l/20))
        
        normalized_dist_y = distance_y / y_sym
        normalized_dist_x = distance_x / (l/2)
        
        # 只要靠近任意一条裂缝，网格就加密
        normalized_dist = min(normalized_dist_y, normalized_dist_x)
        return size_crack + (size_bulk - size_crack) * min(normalized_dist, 1.0)

    gmsh.model.mesh.setSizeCallback(density_field)
    gmsh.model.mesh.generate(2)

    # 3. 执行工具箱中的对称与清洗操作 (向上镜像生成上半区)
    enforce_y_symmetry(symmetry_y_coord=y_sym)

    output_path = f"/tmp/{output_name}.msh"
    gmsh.write(output_path)
    strip_1d_elements(output_path)

    gmsh.finalize()
    return output_path

def inject_dune_interface(dune_grid, width=4.0, height=4.0):
    """
    后处理步骤：遍历 DUNE 网格，提取相交的 1D 骨架。
    """
    multi_domain_grid = dune_grid.hierarchicalGrid
    l = width
    y_sym = height / 2.0
    
    for element in dune_grid.elements:
        for intersection in dune_grid.intersections(element):
            center = intersection.geometry.center
            x, y = center[0], center[1]
            
            # 1. 识别水平裂缝: x 在 [1.8, 2.4] 内，y严格等于2.0
            # 注意: l/2 - l/20 = 1.8; l/2 + 2*l/20 = 2.4
            is_horizontal = (x > l/2 - l/20 - 1e-6) and (x < l/2 + 2*l/20 + 1e-6) and (abs(y - y_sym) < 1e-6)
            
            # 2. 识别垂直裂缝: x 严格等于2.6，y 在 [1.8, 2.2] 内
            # 注意: l/2 + 3*l/20 = 2.6
            is_vertical = (abs(x - (l/2 + 3*l/20)) < 1e-6) and (y > y_sym - l/20 - 1e-6) and (y < y_sym + l/20 + 1e-6)
            
            if is_horizontal or is_vertical:
                multi_domain_grid.addInterface(intersection)