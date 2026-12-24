import sys  
sys.path.append('../src')  
  
def quick_test():  
    """快速测试个性化Blink模块的基本功能"""  
    try:  
        # 导入测试  
        import personalized_blink  
        from data import make_dataset  
          
        print("✓ 模块导入成功")  
          
        # 加载小数据集进行测试  
        graph = make_dataset("cora", root="../data")  
        linkless_graph = graph.clone()  
        linkless_graph.edge_index = None  
          
        # 基本功能测试  
        client = personalized_blink.PersonalizedClient(eps=2, delta=0.1, data=graph)  
        server = personalized_blink.PersonalizedServer(eps=2, delta=0.1, data=linkless_graph)  
          
        print("✓ 客户端和服务器初始化成功")  
          
        # 简单的执行测试  
        priv_adj, priv_deg = client.AddLDP()  
        server.receive(priv_adj, priv_deg)  
        server.estimate()  
          
        print("✓ 基本流程执行成功")  
        print("个性化Blink模块工作正常！")  
          
    except Exception as e:  
        print(f"✗ 测试失败: {e}")  
        return False  
      
    return True  
  
if __name__ == "__main__":  
    quick_test()