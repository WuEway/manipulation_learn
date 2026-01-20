from setuptools import setup, find_packages

package_name = 'act_woosh_client'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='wuyiwei',
    maintainer_email='wuyiwei@example.com',
    description='ROS2 client for ACT Woosh manipulation policy server',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'act_client = act_woosh_client.main:main',
        ],
    },
)
