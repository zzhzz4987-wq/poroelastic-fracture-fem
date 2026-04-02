在VS code终端中运行此代码步骤:

#确保电脑中安装了Docker,终端中输入以下代码进入虚拟环境
docker run -it --rm -v ${PWD}:/app -w /app ghcr.io/samuelburbulla/dune-mmesh:master 

#激活虚拟环境
source /venv/bin/activate

#补齐绘图包 matplotlib
pip install matplotlib

#运行 算例1 裂缝局部网格尺寸hf=0.04 模拟时间t=1.5
python3 main.py simulate --scenario 1 --hf 0.04 --time 1.5


powercfg.exe /hibernate on
shutdown /h
