# 创建目录并进入
New-Item -ItemType Directory -Force PHD-Gen | Out-Null
Set-Location PHD-Gen

# 初始化 Git 仓库
git init

# 创建 README.md（使用 New-Item）
New-Item README.md -ItemType File -Force | Out-Null

# 添加并提交
git add README.md
git commit -m "first commit"

# 添加远程仓库
git remote add origin https://gitee.com/tsinghua-university-iDLab-GOPS/phd-gen.git

# 推送
git push -u origin master