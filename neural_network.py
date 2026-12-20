import numpy as np
class NeuralNetwork:
  def __init__(self,input_nodes,hidden_nodes,outer_nodes,lr):
    self.lr=lr
    self.w1=np.random.randn(hidden_nodes,input_nodes)*np.sqrt(2/(input_nodes+hidden_nodes))
    self.b1=np.zeros((hidden_nodes,1))
    self.w2=np.random.randn(outer_nodes,hidden_nodes)*np.sqrt(2/(hidden_nodes+outer_nodes))
    self.b2=np.zeros((outer_nodes,1))
  def sigmoid(self,z):
    return 1/(1+np.exp(-z))
  def loss(self,a2,Y):
    self.m=len(Y[0])
    epsilon=1e-7
    a2=np.clip(a2,1e-7,1-1e-7)
    return -(np.sum(Y*np.log(a2)+(1-Y)*np.log(1-a2)))/self.m
  def forward(self,X):
    self.z1=np.dot(self.w1,X)+self.b1
    self.a1=self.sigmoid(self.z1)
    self.z2=np.dot(self.w2,self.a1)+self.b2
    self.a2=self.sigmoid(self.z2)
  def backward(self,X,Y):
    self.m=len(Y[0])
    self.delta2=self.a2-Y
    self.delta1=np.dot(self.w2.T,self.delta2)*(self.a1*(1-self.a1))
    self.dw2=np.dot(self.delta2,self.a1.T)/self.m
    self.db1=np.sum(self.delta1,axis=1,keepdims=True)/self.m
    self.dw1=np.dot(self.delta1,X.T)/self.m
    self.db2=np.sum(self.delta2,axis=1,keepdims=True)/self.m
    self.w1=self.w1-self.dw1*self.lr
    self.b1=self.b1-self.db1*self.lr
    self.w2=self.w2-self.dw2*self.lr
    self.b2=self.b2-self.db2*self.lr


  # def train(self,X,Y,epochs):
  #   for epoch in range(epochs):
  #     self.forward(X)
  #     if(epoch%10==0):
  #       print(self.loss(self.a2,Y))
  #     self.backward(X,Y)


  def train(self,X,Y,epochs,batch_size):
    m=len(X[0])
    for epoch in range(epochs):
      indices=np.random.permutation(m)
      X_shuffled=X[:,indices]
      Y_shuffled=Y[:,indices]

      total_loss=0
      for i in range(0,m,batch_size):
        X_batch=X_shuffled[:,i:i+batch_size]
        Y_batch=Y_shuffled[:,i:i+batch_size]
        self.forward(X_batch)
        batch_loss=self.loss(self.a2,Y_batch)
        total_loss+=batch_loss*X_batch.shape[1]
        self.backward(X_batch,Y_batch)
      epoch_loss = total_loss / m

        # Display loss after every epoch
      print(f"Epoch {epoch+1}: Loss = {epoch_loss:.6f}")



  def predict(self,X):
     self.forward(X)
     return np.argmax(self.a2,axis=0)
    
  def accuracy(self, X, Y):
    predictions = self.predict(X)
    return np.sum(predictions == Y) * 100 / len(Y)
  
  def save(self,filename):
      np.savez(filename,
      w1=self.w1,
      b1=self.b1,
      w2=self.w2,
      b2=self.b2)
  
  def load(self, filename):
    data = np.load(filename)

    self.w1 = data["w1"]
    self.b1 = data["b1"]
    self.w2 = data["w2"]
    self.b2 = data["b2"]

    data.close()
