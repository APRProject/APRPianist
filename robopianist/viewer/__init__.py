                                        
                                         
 
                                                                 
                                                                  
                                         
 
                                               
 
                                                                     
                                                                   
                                                                           
                                                                     
                                
                                                                              

"""Suite environments viewer package."""


from robopianist.viewer import application


def launch(
    environment_loader, policy=None, title="RoboPianist", width=1024, height=768
) -> None:
    app = application.Application(title=title, width=width, height=height)
    app.launch(environment_loader=environment_loader, policy=policy)
