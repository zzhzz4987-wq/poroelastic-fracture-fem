import gmsh
from grids.mesh_tools import enforce_y_symmetry, strip_1d_elements

def build_fracture_mesh(size_bulk, size_crack, width=4.0, height=4.0, output_name="center_crack"):
    """
    生成一个包含中心预制裂缝的对称局部加密网格。
    """
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2) # DUNE 强制兼容要求

    gmsh.model.add(output_name)
    geo = gmsh.model.geo

    # 1. 绘制下半区 (y 从 0 到 height/2)
    y_sym = height / 2.0
    
    p1 = geo.addPoint(0, 0, 0, size_bulk)
    p2 = geo.addPoint(width, 0, 0, size_bulk)
    p3 = geo.addPoint(width, y_sym, 0, size_bulk)
    p4 = geo.addPoint(0, y_sym, 0, size_bulk)

    geo.addLine(p1, p2)
    geo.addLine(p2, p3)
    # 这条线将是裂缝扩展的“高速公路”，我们保留它
    geo.addLine(p3, p4) 
    geo.addLine(p4, p1)

    geo.addCurveLoop([1, 2, 3, 4], 1)
    geo.addPlaneSurface([1], 1)
    geo.synchronize()

    # 2. 物理驱动的网格加密
    def density_field(dim, tag, x, y, z, lc):
        # 💡 保持原逻辑：在 y=2.0 附近生成一条横贯全图的高密度网格带
        # 这对于中心裂缝向左右两端扩展是非常完美的
        distance_to_crack = abs(y - y_sym)
        normalized_dist = distance_to_crack / y_sym
        return size_crack + (size_bulk - size_crack) * normalized_dist

    gmsh.model.mesh.setSizeCallback(density_field)
    gmsh.model.mesh.generate(2)

    # 3. 执行工具箱中的对称与清洗操作
    enforce_y_symmetry(symmetry_y_coord=y_sym)

    output_path = f"/tmp/{output_name}.msh"
    gmsh.write(output_path)
    strip_1d_elements(output_path)

    gmsh.finalize()
    return output_path


def inject_dune_interface(dune_grid, width=4.0, height=4.0, crack_start=1.8, crack_end=2.2):
    """
    后处理步骤：遍历 DUNE 加载的网格，识别骨架并注入 1D 混合维度界面 (中心裂缝)。
    """
    multi_domain_grid = dune_grid.hierarchicalGrid
    y_sym = height / 2.0
    
    for element in dune_grid.elements:
        for intersection in dune_grid.intersections(element):
            center = intersection.geometry.center
            
            # 拓扑探测逻辑 (已重构为中心裂缝)：
            # 1. 严格位于对称轴上 (y == y_sym)
            # 2. x 坐标处于预设的中心裂缝范围内 (x in [1.8, 2.2])
            is_on_symmetry_axis = abs(center[1] - y_sym) < 1e-6
            is_within_crack_zone = (center[0] >= crack_start - 1e-6) and (center[0] <= crack_end + 1e-6)
            
            if is_on_symmetry_axis and is_within_crack_zone:
                # 触发 dune-mmesh 的降维黑科技，在中心 [1.8, 2.2] 处切开网格注入初始界面
                multi_domain_grid.addInterface(intersection)