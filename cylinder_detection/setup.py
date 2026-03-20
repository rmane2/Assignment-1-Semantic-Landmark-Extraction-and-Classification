from setuptools import find_packages, setup

package_name = 'cylinder_detection'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Rohit Mane',
    maintainer_email='rmane2@asu.edu',
    description='TODO: RAS598_Assignment_1_Cylinder_Detection',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'cylinder_node = cylinder_detection.cylinder_node:main',
        ],
    },
)
