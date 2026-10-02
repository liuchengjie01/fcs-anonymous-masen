from multiprocessing import Pool

from tqdm import tqdm


def multi_process(cores, func, batch_args: list, description='process'):
    res_l = []
    p = Pool(cores)
    pbar = tqdm(total=len(batch_args))
    pbar.set_description(description)
    pbar_update = lambda *args: pbar.update(1)
    def pbar_err_update(*args):
        print(f'[!] {description} error: {args}')
        pbar_update()
    for args in batch_args:
        res = p.apply_async(func, args, callback=pbar_update, error_callback=pbar_err_update)
        res_l.append(res)
    p.close()
    p.join()
    print(f'[+] all process finished')
    ans = []
    for res in res_l:
        if not res.successful():
            continue
        ans.append(res.get())
    return ans