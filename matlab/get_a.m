function a = get_a(x,f,lb,ub,vars)
    if isConvex(f)
        a = 0;
        return;
    end
    h = jacobian(jacobian(f,vars),vars);
    len = length(h);
     for i = 1 : len;
        for j = 1 : len;
            if i == j
                h(i,j) = abs(h(i,j));
            end
        end
     end    
    for i = 1 : len;
        for j = 2 : len;
             h(i,1) = h(i,1) + h(i,j);     
        end
    end
    vec = zeros(len,1);
    for i = 1 : len
       [x,fval] = fmincon(@(x) myFun1(x,-h(i,1)),lb,[],[],[],[],lb,ub);
       vec(i) = -fval;
    end
    lambda = max(vec);
    a = vpa(max(lambda,0));
end

% function a = get_a(x,f,lb,ub,vars)
%     h = jacobian(jacobian(f,vars),vars)
%     eigValues = eig(h)
%      for i = 1 : length(eigValues);
%         [x,fval] = fmincon(@(x) myFun1(x,eigValues(i)),lb,[],[],[],[],lb,ub);
%         if (i == 1)
%             a = fval;
%         elseif (fval < a)
%                 a = fval;
%         end
%      end
%     a = vpa(-0.5*(a));
%     if a < 0
%         a = 0;
%     end
% end