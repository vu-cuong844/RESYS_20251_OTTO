# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T15:57:49.307939Z","iopub.execute_input":"2026-01-05T15:57:49.30832Z","iopub.status.idle":"2026-01-05T15:57:49.336607Z","shell.execute_reply.started":"2026-01-05T15:57:49.30823Z","shell.execute_reply":"2026-01-05T15:57:49.335745Z"}}
# Balance of type weighting
# 0:clicks 1:carts 2:orders
type_weight = {0:0.5,
               1:9,
               2:0.5}

# Use top X for clicks, carts and orders
clicks_th = 15
carts_th  = 20
orders_th = 20


# %% [markdown]
# # 📌Step 1 - Candidate Generation with RAPIDS
# For candidate generation, we build three co-visitation matrices. One computes the popularity of cart/order given a user's previous click/cart/order. We apply type weighting to this matrix. One computes the popularity of cart/order given a user's previous cart/order. We call this "buy2buy" matrix. One computes the popularity of clicks given a user previously click/cart/order.  We apply time weighting to this matrix. We will use RAPIDS cuDF GPU to compute these matrices quickly!

# %% [markdown]
# # Import libraries

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T15:57:49.338923Z","iopub.execute_input":"2026-01-05T15:57:49.339243Z","iopub.status.idle":"2026-01-05T15:57:52.036088Z","shell.execute_reply.started":"2026-01-05T15:57:49.339209Z","shell.execute_reply":"2026-01-05T15:57:52.035189Z"}}
import pandas as pd, numpy as np
from tqdm.notebook import tqdm
import os, sys, pickle, glob, gc
from collections import Counter
import cudf, itertools
print('We will use RAPIDS version',cudf.__version__)

# %% [markdown]
# ## 📌Compute Three Co-visitation Matrices with RAPIDS
# We will compute 3 co-visitation matrices using RAPIDS cuDF on GPU. This is 30x faster than using Pandas CPU like other public notebooks! For maximum speed, set the variable `DISK_PIECES` to the smallest number possible based on the GPU you are using without incurring memory errors. If you run this code offline with 32GB GPU ram, then you can use `DISK_PIECES = 1` and compute each co-visitation matrix in almost 1 minute! Kaggle's GPU only has 16GB ram, so we use `DISK_PIECES = 4` and it takes an amazing 3 minutes each! Below are some of the tricks to speed up computation
# * Use RAPIDS cuDF GPU instead of Pandas CPU
# * Read disk once and save in CPU RAM for later GPU multiple use
# * Process largest amount of data possible on GPU at one time
# * Merge data in two stages. Multiple small to single medium. Multiple medium to single large.
# * Write result as parquet instead of dictionary

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T15:57:52.037144Z","iopub.execute_input":"2026-01-05T15:57:52.037423Z","iopub.status.idle":"2026-01-05T15:58:35.667573Z","shell.execute_reply.started":"2026-01-05T15:57:52.037398Z","shell.execute_reply":"2026-01-05T15:58:35.666669Z"}}

# CACHE FUNCTIONS
def read_file(f):
    return cudf.DataFrame( data_cache[f] )

def read_file_to_cache(f):
    df = pd.read_parquet(f)
    df.ts = (df.ts/1000).astype('int32')
    df['type'] = df['type'].map(type_labels).astype('int8')
    return df

# CACHE THE DATA ON CPU BEFORE PROCESSING ON GPU
data_cache = {}
type_labels = {'clicks':0, 'carts':1, 'orders':2}
files = glob.glob('../input/otto-chunk-data-inparquet-format/*_parquet/*')
for f in files: data_cache[f] = read_file_to_cache(f)

# CHUNK PARAMETERS
READ_CT = 5
OUTER_CHUNK_NUM = 6
CHUNK_NUM = int( np.ceil( len(files) / OUTER_CHUNK_NUM ))
print(f'We will process {len(files)} files, in groups of {READ_CT} and chunks of {CHUNK_NUM}.')

# %% [markdown]
# # 📔Matrix weight function

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T15:58:35.668936Z","iopub.execute_input":"2026-01-05T15:58:35.669209Z","iopub.status.idle":"2026-01-05T15:58:35.674757Z","shell.execute_reply.started":"2026-01-05T15:58:35.669184Z","shell.execute_reply":"2026-01-05T15:58:35.673761Z"}}
def weights_func_carts_order(df):
    df['wgt'] = df.type_y.map(type_weight)
    return df

def weights_func_orders(df):
    df['wgt'] = 1
    return df

def weights_func_clicks(df):
    df['wgt'] = 1 + 3*(df.ts_x - 1659304800)/(1662328791-1659304800)
    # 1659304800 : minimum timestamp
    # 1662328791 : maximum timestamp
    return df

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T15:58:35.675676Z","iopub.execute_input":"2026-01-05T15:58:35.675946Z","iopub.status.idle":"2026-01-05T15:58:35.685991Z","shell.execute_reply.started":"2026-01-05T15:58:35.675923Z","shell.execute_reply":"2026-01-05T15:58:35.68523Z"}}
def drop_dupli_cols_for_clicks(df):
    df = df[['session', 'aid_x', 'aid_y','ts_x']].drop_duplicates(['session', 'aid_x', 'aid_y'])
    return df

def drop_dupli_cols_for_carts_orders(df):
    df = df[['session', 'aid_x', 'aid_y','type_y']].drop_duplicates(['session', 'aid_x', 'aid_y','type_y'])
    return df

# %% [markdown]
# # 📔Co-visitation matrix function

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T15:58:35.687201Z","iopub.execute_input":"2026-01-05T15:58:35.687449Z","iopub.status.idle":"2026-01-05T15:58:35.701402Z","shell.execute_reply.started":"2026-01-05T15:58:35.687427Z","shell.execute_reply":"2026-01-05T15:58:35.700757Z"}}
def co_visitation_matrix(
    files: list,
    read_part_id: int,
    read_size: float,
    weights_func,
    drop_dupli_func,
    outer_chunk_num=6,
    attention_period=24*60*60,
    drop_th_sess_num=30,
    attention_type=None,
    save_top_k=20
):
    # MERGE IS FASTEST PROCESSING CHUNKS WITHIN CHUNKS
    # => OUTER CHUNKS
    for outer_chk_id in range(outer_chunk_num):
        start_chk_id = outer_chk_id * CHUNK_NUM
        end_chk_id = min( (outer_chk_id+1)*CHUNK_NUM, len(files) )
        
        for inner_chk_id in range(start_chk_id, end_chk_id, READ_CT):
            df = [read_file(files[inner_chk_id])]
            # read inner chunk files
            for i in range(1, READ_CT): 
                if (inner_chk_id+i) < end_chk_id:
                    df.append( read_file(files[(inner_chk_id+i)]) )

            df = cudf.concat(df,ignore_index=True,axis=0)
            # ** SPECIFY BY ARG **
            if attention_type is not None:
                df = df.loc[df['type'].isin(attention_type)]
            df = df.sort_values(['session','ts'],ascending=[True,False])

            # USE TAIL OF SESSION
            df = df.reset_index(drop=True)
            df['n'] = df.groupby('session').cumcount()
            # ** SPECIFY BY ARG **
            df = df.loc[df.n < drop_th_sess_num].drop('n',axis=1)

            # CREATE PAIRS
            df = df.merge(df,on='session')
            # ** SPECIFY BY ARG **
            df = df.loc[ ((df.ts_x - df.ts_y).abs()< attention_period) & (df.aid_x != df.aid_y) ]

            # MEMORY MANAGEMENT COMPUTE IN PARTS
            # ** SPECIFY BY ARG **
            df = df.loc[(df.aid_x >= read_part_id*read_size)&(df.aid_x < (read_part_id+1)*read_size)]

            # ASSIGN WEIGHTS
            # ** SPECIFY BY ARG **
            df = drop_dupli_func(df)
            df = weights_func(df)
            df = df[['aid_x','aid_y','wgt']]
            df.wgt = df.wgt.astype('float32')
            df = df.groupby(['aid_x','aid_y']).wgt.sum()

            # COMBINE INNER CHUNKS
            if inner_chk_id == start_chk_id:
                df_tmp_inner_chk = df
            else:
                df_tmp_inner_chk = df_tmp_inner_chk.add(df, fill_value=0)
            print(inner_chk_id,', ',end='')

        print()

        # COMBINE OUTER CHUNKS
        if start_chk_id == 0:
            co_vis_matrix = df_tmp_inner_chk
        else:
            co_vis_matrix = co_vis_matrix.add(df_tmp_inner_chk, fill_value=0)

        del df_tmp_inner_chk, df
        gc.collect()
        
    # CONVERT MATRIX TO DICTIONARY
    co_vis_matrix = co_vis_matrix.reset_index()
    co_vis_matrix = co_vis_matrix.sort_values(['aid_x','wgt'],ascending=[True,False])
    
    # SAVE TOP K
    co_vis_matrix = co_vis_matrix.reset_index(drop=True)
    co_vis_matrix['n'] = co_vis_matrix.groupby('aid_x').aid_y.cumcount()
    co_vis_matrix = co_vis_matrix.loc[co_vis_matrix.n<save_top_k].drop('n',axis=1)

    return co_vis_matrix

# %% [markdown]
# ## 1) "Carts Orders" Co-visitation Matrix - Type Weighted

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T15:58:35.703752Z","iopub.execute_input":"2026-01-05T15:58:35.703978Z","iopub.status.idle":"2026-01-05T16:01:51.523295Z","shell.execute_reply.started":"2026-01-05T15:58:35.703958Z","shell.execute_reply":"2026-01-05T16:01:51.522323Z"}}

# USE SMALLEST DISK_PIECES POSSIBLE WITHOUT MEMORY ERROR
DISK_PIECES = 4
SIZE = 1.86e6/DISK_PIECES

# COMPUTE IN PARTS FOR MEMORY MANGEMENT
for PART in range(DISK_PIECES):
    print()
    print('### DISK PART',PART+1)
    
    co_vis_matrix = co_visitation_matrix(
        files,
        PART, # read settings
        SIZE, # read settings
        weights_func_carts_order,
        drop_dupli_cols_for_carts_orders,
        outer_chunk_num=6,
        attention_period=24*60*60,
        drop_th_sess_num=30,
        attention_type=None,
        save_top_k=carts_th
    )

    # SAVE PART TO DISK (convert to pandas first uses less memory)
    co_vis_matrix.to_pandas().to_parquet(f'top_{carts_th}_carts_orders_{PART}.pqt')

# %% [markdown]
# ## 2) "Buy2Buy" Co-visitation Matrix

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:01:51.524802Z","iopub.execute_input":"2026-01-05T16:01:51.525174Z","iopub.status.idle":"2026-01-05T16:02:20.69362Z","shell.execute_reply.started":"2026-01-05T16:01:51.525138Z","shell.execute_reply":"2026-01-05T16:02:20.692621Z"}}

# USE SMALLEST DISK_PIECES POSSIBLE WITHOUT MEMORY ERROR
DISK_PIECES = 1
SIZE = 1.86e6/DISK_PIECES

# COMPUTE IN PARTS FOR MEMORY MANGEMENT
for PART in range(DISK_PIECES):
    print()
    print('### DISK PART',PART+1)
    
    co_vis_matrix = co_visitation_matrix(
        files,
        PART, # read settings
        SIZE, # read settings
        weights_func_orders,
        drop_dupli_cols_for_carts_orders,
        outer_chunk_num=6,
        attention_period=7*24*60*60,
        drop_th_sess_num=30,
        attention_type=[1, 2],# ONLY WANT CARTS AND ORDER
        save_top_k=orders_th
    )

    # SAVE PART TO DISK (convert to pandas first uses less memory)
    co_vis_matrix.to_pandas().to_parquet(f'top_{orders_th}_buy2buy_{PART}.pqt')
    # SAVE PART TO DISK (convert to pandas first uses less memory)
    co_vis_matrix.to_pandas().to_parquet(f'top_{orders_th}_buy2buy_{PART}.pqt')

# %% [markdown]
# ## 3) "Clicks" Co-visitation Matrix - Time Weighted

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:02:20.694986Z","iopub.execute_input":"2026-01-05T16:02:20.695611Z","iopub.status.idle":"2026-01-05T16:05:29.883207Z","shell.execute_reply.started":"2026-01-05T16:02:20.695569Z","shell.execute_reply":"2026-01-05T16:05:29.882275Z"}}

# USE SMALLEST DISK_PIECES POSSIBLE WITHOUT MEMORY ERROR
DISK_PIECES = 4
SIZE = 1.86e6/DISK_PIECES

# COMPUTE IN PARTS FOR MEMORY MANGEMENT
for PART in range(DISK_PIECES):
    print()
    print('### DISK PART',PART+1)

    co_vis_matrix = co_visitation_matrix(
        files,
        PART, # read settings
        SIZE, # read settings
        weights_func_clicks,
        drop_dupli_cols_for_clicks,
        outer_chunk_num=6,
        attention_period=24*60*60,
        drop_th_sess_num=30,
        attention_type=None,
        save_top_k=clicks_th
    )

    # SAVE PART TO DISK (convert to pandas first uses less memory)
    co_vis_matrix.to_pandas().to_parquet(f'top_{clicks_th}_clicks_{PART}.pqt')

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:05:29.884471Z","iopub.execute_input":"2026-01-05T16:05:29.884858Z","iopub.status.idle":"2026-01-05T16:05:30.041202Z","shell.execute_reply.started":"2026-01-05T16:05:29.884827Z","shell.execute_reply":"2026-01-05T16:05:30.040136Z"}}
# FREE MEMORY
del data_cache, co_vis_matrix
_ = gc.collect()

# %% [markdown]
# # 📌ReRank (choose 20) using handcrafted rules
# <div class="alert alert-block alert-info" style="font-size:14px; font-family:verdana;">
#     📌For description of the handcrafted rules, read following notebook: <a href="https://www.kaggle.com/code/cdeotte/candidate-rerank-model-lb-0-575" target="_blank" style="color:#ff7f7f;">Candidate ReRank Model - [LB 0.575] by cdeotte</a>
# </div>

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:05:30.042452Z","iopub.execute_input":"2026-01-05T16:05:30.042745Z","iopub.status.idle":"2026-01-05T16:05:31.15469Z","shell.execute_reply.started":"2026-01-05T16:05:30.042693Z","shell.execute_reply":"2026-01-05T16:05:31.153424Z"}}
def load_test():    
    dfs = []
    for e, chunk_file in enumerate(glob.glob('../input/otto-chunk-data-inparquet-format/test_parquet/*')):
        chunk = pd.read_parquet(chunk_file)
        chunk.ts = (chunk.ts/1000).astype('int32')
        chunk['type'] = chunk['type'].map(type_labels).astype('int8')
        dfs.append(chunk)
    return pd.concat(dfs).reset_index(drop=True) #.astype({"ts": "datetime64[ms]"})

test_df = load_test()
print('Test data has shape',test_df.shape)
test_df.head()

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:05:31.155984Z","iopub.execute_input":"2026-01-05T16:05:31.156429Z","iopub.status.idle":"2026-01-05T16:06:50.412157Z","shell.execute_reply.started":"2026-01-05T16:05:31.156393Z","shell.execute_reply":"2026-01-05T16:06:50.411235Z"}}

def pqt_to_dict(df):
    return df.groupby('aid_x').aid_y.apply(list).to_dict()

# LOAD THREE CO-VISITATION MATRICES
top_k_clicks = pqt_to_dict( pd.read_parquet(f'top_{clicks_th}_clicks_0.pqt') )

for k in range(1,DISK_PIECES): 
    top_k_clicks.update( pqt_to_dict( pd.read_parquet(f'top_{clicks_th}_clicks_{k}.pqt') ) )


top_k_buys = pqt_to_dict( pd.read_parquet(f'top_{carts_th}_carts_orders_0.pqt') )

for k in range(1,DISK_PIECES): 
    top_k_buys.update( pqt_to_dict( pd.read_parquet(f'top_{carts_th}_carts_orders_{k}.pqt') ) )

top_k_buy2buy = pqt_to_dict( pd.read_parquet(f'top_{orders_th}_buy2buy_0.pqt') )

# TOP CLICKS AND ORDERS IN TEST
#top_clicks = test_df.loc[test_df['type']=='clicks','aid'].value_counts().index.values[:20]
#top_orders = test_df.loc[test_df['type']=='orders','aid'].value_counts().index.values[:20]

print('Here are size of our 3 co-visitation matrices:')
print( len( top_k_clicks ), len( top_k_buy2buy ), len( top_k_buys ) )

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:06:50.413245Z","iopub.execute_input":"2026-01-05T16:06:50.413499Z","iopub.status.idle":"2026-01-05T16:06:50.776934Z","shell.execute_reply.started":"2026-01-05T16:06:50.413463Z","shell.execute_reply":"2026-01-05T16:06:50.775877Z"}}
top_clicks = test_df.loc[test_df['type']== 0,'aid'].value_counts().index.values[:20] 
top_carts = test_df.loc[test_df['type']== 1,'aid'].value_counts().index.values[:20]
top_orders = test_df.loc[test_df['type']== 2,'aid'].value_counts().index.values[:20]

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:06:50.778173Z","iopub.execute_input":"2026-01-05T16:06:50.778446Z","iopub.status.idle":"2026-01-05T16:06:50.820615Z","shell.execute_reply.started":"2026-01-05T16:06:50.778421Z","shell.execute_reply":"2026-01-05T16:06:50.819759Z"}}
small_top_clicks = top_clicks[:20]
def suggest_clicks(df):
    # USER HISTORY AIDS AND TYPES
    aids=df.aid.tolist()
    types = df.type.tolist()
    unique_aids = list(dict.fromkeys(aids[::-1] ))
    # RERANK CANDIDATES USING WEIGHTS
    if len(unique_aids)>=20:
        weights=np.logspace(0.1,1,len(aids),base=2, endpoint=True)-1
        aids_temp = Counter() 
        # RERANK BASED ON REPEAT ITEMS AND TYPE OF ITEMS
        for aid,w,t in zip(aids,weights,types): 
            aids_temp[aid] += w * type_weight[t]
        sorted_aids = [k for k,v in aids_temp.most_common(20)]
        return sorted_aids
    # USE "CLICKS" CO-VISITATION MATRIX
    aids2 = list(itertools.chain(*[top_k_clicks[aid] for aid in unique_aids if aid in top_k_clicks]))
    # RERANK CANDIDATES
    top_aids2 = [aid2 for aid2, cnt in Counter(aids2).most_common(20) if aid2 not in unique_aids]    
    result = unique_aids + top_aids2[:20 - len(unique_aids)]
    # USE TOP20 TEST CLICKS
    #return result + list(top_clicks)[:20-len(result)]
    # FIXED BY tetsuro731, remove duplicate
    set_result = set(result)
    return result + [i for i in small_top_clicks if i not in set_result][:20 - len(result)]

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:06:50.821784Z","iopub.execute_input":"2026-01-05T16:06:50.822053Z","iopub.status.idle":"2026-01-05T16:06:50.8389Z","shell.execute_reply.started":"2026-01-05T16:06:50.822015Z","shell.execute_reply":"2026-01-05T16:06:50.837997Z"}}
small_top_carts = top_carts[:20]
def suggest_carts(df):
    # User history aids and types
    aids = df.aid.tolist()
    types = df.type.tolist()
    
    # UNIQUE AIDS AND UNIQUE BUYS
    unique_aids = list(dict.fromkeys(aids[::-1] ))
    df = df.loc[(df['type'] == 0)|(df['type'] == 1)]
    unique_buys = list(dict.fromkeys(df.aid.tolist()[::-1]))
    
    # Rerank candidates using weights
    if len(unique_aids) >= 20:
        weights=np.logspace(0.5,1,len(aids),base=2, endpoint=True)-1
        aids_temp = Counter() 
        
        # Rerank based on repeat items and types of items
        for aid,w,t in zip(aids,weights,types): 
            aids_temp[aid] += w * type_weight[t]
        
        # Rerank candidates using"top_20_carts" co-visitation matrix
        aids2 = list(itertools.chain(*[top_k_buys[aid] for aid in unique_buys if aid in top_k_buys]))
        for aid in aids2: aids_temp[aid] += 0.1
        sorted_aids = [k for k,v in aids_temp.most_common(20)]
        return sorted_aids
    
    # Use "cart order" and "clicks" co-visitation matrices
    aids1 = list(itertools.chain(*[top_k_clicks[aid] for aid in unique_aids if aid in top_k_clicks]))
    aids2 = list(itertools.chain(*[top_k_buys[aid] for aid in unique_aids if aid in top_k_buys]))
    
    # RERANK CANDIDATES
    top_aids2 = [aid2 for aid2, cnt in Counter(aids1+aids2).most_common(20) if aid2 not in unique_aids] 
    result = unique_aids + top_aids2[:20 - len(unique_aids)]
    
    # USE TOP20 TEST ORDERS
    #return result + list(top_carts)[:20-len(result)]
    # FIXED BY tetsuro731, remove duplicate
    set_result = set(result)
    return result + [i for i in small_top_carts if i not in set_result][:20 - len(result)]

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:06:50.83996Z","iopub.execute_input":"2026-01-05T16:06:50.840191Z","iopub.status.idle":"2026-01-05T16:06:50.853822Z","shell.execute_reply.started":"2026-01-05T16:06:50.840169Z","shell.execute_reply":"2026-01-05T16:06:50.853076Z"}}
small_top_orders = top_orders[:20]
def suggest_buys(df):
    # USER HISTORY AIDS AND TYPES
    aids=df.aid.tolist()
    types = df.type.tolist()
    # UNIQUE AIDS AND UNIQUE BUYS
    unique_aids = list(dict.fromkeys(aids[::-1] ))
    df = df.loc[(df['type']==1)|(df['type']==2)]
    unique_buys = list(dict.fromkeys( df.aid.tolist()[::-1] ))
    # RERANK CANDIDATES USING WEIGHTS
    if len(unique_aids)>=20:
        weights=np.logspace(0.5,1,len(aids),base=2, endpoint=True)-1
        aids_temp = Counter() 
        # RERANK BASED ON REPEAT ITEMS AND TYPE OF ITEMS
        for aid,w,t in zip(aids,weights,types): 
            aids_temp[aid] += w * type_weight[t]
        # RERANK CANDIDATES USING "BUY2BUY" CO-VISITATION MATRIX
        aids3 = list(itertools.chain(*[top_k_buy2buy[aid] for aid in unique_buys if aid in top_k_buy2buy]))
        for aid in aids3: aids_temp[aid] += 0.1
        sorted_aids = [k for k,v in aids_temp.most_common(20)]
        return sorted_aids
    # USE "CART ORDER" CO-VISITATION MATRIX
    aids2 = list(itertools.chain(*[top_k_buys[aid] for aid in unique_aids if aid in top_k_buys]))
    # USE "BUY2BUY" CO-VISITATION MATRIX
    aids3 = list(itertools.chain(*[top_k_buy2buy[aid] for aid in unique_buys if aid in top_k_buy2buy]))
    # RERANK CANDIDATES
    top_aids2 = [aid2 for aid2, cnt in Counter(aids2+aids3).most_common(20) if aid2 not in unique_aids] 
    result = unique_aids + top_aids2[:20 - len(unique_aids)]
    # USE TOP20 TEST ORDERS
    #return result + list(top_orders)[:20-len(result)]
    # FIXED BY tetsuro731, remove duplicate
    set_result = set(result)
    return result + [i for i in small_top_orders if i not in set_result][:20 - len(result)]

# %% [markdown]
# # Create Submission CSV
# Inferring test data with Pandas groupby is slow. We need to accelerate the following code.

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:06:50.855004Z","iopub.execute_input":"2026-01-05T16:06:50.855732Z","iopub.status.idle":"2026-01-05T16:50:20.311075Z","shell.execute_reply.started":"2026-01-05T16:06:50.855679Z","shell.execute_reply":"2026-01-05T16:50:20.310137Z"}}


pred_df_clicks = test_df.sort_values(["session", "ts"]).groupby(["session"]).apply(
    lambda x: suggest_clicks(x)
)
del small_top_clicks
gc.collect()

pred_df_carts = test_df.sort_values(["session", "ts"]).groupby(["session"]).apply(
    lambda x: suggest_carts(x)
)
del small_top_carts
gc.collect()

pred_df_buys = test_df.sort_values(["session", "ts"]).groupby(["session"]).apply(
    lambda x: suggest_buys(x)
)
del small_top_orders
gc.collect()

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:50:20.312207Z","iopub.execute_input":"2026-01-05T16:50:20.312477Z","iopub.status.idle":"2026-01-05T16:50:23.232261Z","shell.execute_reply.started":"2026-01-05T16:50:20.312452Z","shell.execute_reply":"2026-01-05T16:50:23.231524Z"}}
clicks_pred_df = pd.DataFrame(pred_df_clicks.add_suffix("_clicks"), columns=["labels"]).reset_index()
orders_pred_df = pd.DataFrame(pred_df_buys.add_suffix("_orders"), columns=["labels"]).reset_index()
carts_pred_df = pd.DataFrame(pred_df_carts.add_suffix("_carts"), columns=["labels"]).reset_index()

# %% [code] {"execution":{"iopub.status.busy":"2026-01-05T16:50:23.233184Z","iopub.execute_input":"2026-01-05T16:50:23.233427Z","iopub.status.idle":"2026-01-05T16:51:06.193014Z","shell.execute_reply.started":"2026-01-05T16:50:23.233404Z","shell.execute_reply":"2026-01-05T16:51:06.19212Z"}}
pred_df = pd.concat([clicks_pred_df, orders_pred_df, carts_pred_df])
pred_df.columns = ["session_type", "labels"]
pred_df["labels"] = pred_df.labels.apply(lambda x: " ".join(map(str,x)))
pred_df.to_csv("submission.csv", index=False)
pred_df.head()

# %% [code]
