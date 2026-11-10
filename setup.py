from setuptools import setup, find_packages
setup(
    author='Jolan Lavoisier',
    author_email='jolan.lavoisier@iap.fr',
    description='Event flagging using multiple cuts to find CR inside the GRAND experiment.',
    url='https://github.com/LavoisierJ/flaginator#',
    install_requires=[
        'numpy',
        'matplotlib',
        'awkward',
        # 'grand'
    ],
)