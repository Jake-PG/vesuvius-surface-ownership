import argparse
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree


BASE = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'


def list_bucket(prefix):
    url = BASE + '?' + urlencode({'list-type': 2, 'prefix': prefix, 'delimiter': '/'})
    with urlopen(url, timeout=25) as response:
        xml = ElementTree.fromstring(response.read())
    return [item.text for item in xml.findall('{*}CommonPrefixes/{*}Prefix')], [
        (item.findtext('{*}Key'), int(item.findtext('{*}Size'))) for item in xml.findall('{*}Contents')
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', nargs='+')
    parser.add_argument('--max-files', type=int, default=30)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=10) as pool:
        for prefix, (directories, files) in zip(args.prefix, pool.map(list_bucket, args.prefix)):
            print(prefix)
            for directory in directories:
                print(' ', directory.removeprefix(prefix))
            for name, size in files[:args.max_files]:
                print(' ', name.removeprefix(prefix), size)


if __name__ == '__main__':
    main()
